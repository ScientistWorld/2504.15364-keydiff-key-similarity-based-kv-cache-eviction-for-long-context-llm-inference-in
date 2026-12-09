"""Evaluator-owned block-wise inference engine with a hard KV-cache budget.

The engine owns everything except the eviction decision:
  * prompt processing in blocks of B tokens (B=128), token generation one token at a
    time, greedy decoding;
  * after every block / generated token, if a layer's cache holds more than `budget`
    entries, the eviction policy is asked which `budget` entries to keep; the engine
    validates the answer and gathers the cache itself, so no cache ever holds more than
    `budget` entries after an eviction step (block-wise protocol of the paper, Eq. 6).

Policy interface (see briefing/evaluation.md):
    policy.select(layer, keys, values, positions, budget, queries=None) -> LongTensor
        keys, values : [num_kv_heads, n, head_dim] cached (post-RoPE) keys / values, n > budget,
                       oldest first; the newest block occupies the last entries. Read-only.
        positions    : [num_kv_heads, n] absolute token position of every cached entry.
        queries      : [num_heads, q, head_dim] post-RoPE queries of the block just processed
                       (q = block length during prompt processing, 1 during generation),
                       only passed when policy.needs_queries is True.
        returns      : [num_kv_heads, budget] (or [budget], shared by all heads) distinct
                       integer indices into the n cached entries to keep.
    policy.reset(num_layers=..., num_kv_heads=..., head_dim=..., num_heads=...)  (optional,
        called before every example).
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

ENGINE_VERSION = "kvbench-engine-v1"
_INT_DTYPES = (torch.int64, torch.int32, torch.int16, torch.uint8, torch.int8)


class PolicyViolation(RuntimeError):
    """The eviction policy broke the interface or the budget; the run is failed."""


def load_model(model_dir, device):
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        torch_dtype=torch.float16,
        device_map=device,
        attn_implementation="sdpa",
    )
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    return model, tokenizer


def _rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class _QueryCapture:
    """Keeps the attention inputs of the latest forward call to rebuild post-RoPE queries."""

    def __init__(self, model):
        self.layers = model.model.layers
        self.inputs = [None] * len(self.layers)
        self.enabled = False
        for i, layer in enumerate(self.layers):
            layer.self_attn.register_forward_pre_hook(self._hook(i), with_kwargs=True)

    def _hook(self, i):
        def hook(module, args, kwargs):
            if self.enabled:
                h = kwargs.get("hidden_states", args[0] if args else None)
                pe = kwargs.get("position_embeddings")
                if pe is None:
                    raise RuntimeError("attention layer did not receive position_embeddings")
                self.inputs[i] = (h, pe)
            return None

        return hook

    def queries(self, i):
        h, (cos, sin) = self.inputs[i]
        attn = self.layers[i].self_attn
        bsz, q_len, _ = h.shape
        q = attn.q_proj(h).view(bsz, q_len, -1, attn.head_dim).transpose(1, 2)
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
        q = q * cos + _rotate_half(q) * sin
        return q[0]


class SinkBaseline:
    """Evaluator-owned StreamingLLM / Sink baseline: first 4 tokens + most recent tokens."""

    needs_queries = False

    def __init__(self, sink_tokens=4):
        self.sink_tokens = sink_tokens

    def select(self, layer, keys, values, positions, budget, queries=None):
        n = keys.shape[1]
        s = min(self.sink_tokens, budget)
        idx = torch.cat([
            torch.arange(0, s, device=keys.device),
            torch.arange(n - (budget - s), n, device=keys.device),
        ])
        return idx


class Engine:
    def __init__(self, model, tokenizer, block_size=128):
        self.model = model
        self.tokenizer = tokenizer
        self.block_size = block_size
        cfg = model.config
        self.num_layers = cfg.num_hidden_layers
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)
        self.head_dim = cfg.hidden_size // cfg.num_attention_heads
        eos = set()
        if tokenizer.eos_token_id is not None:
            eos.add(int(tokenizer.eos_token_id))
        gen_eos = getattr(model.generation_config, "eos_token_id", None)
        if isinstance(gen_eos, int):
            eos.add(gen_eos)
        elif gen_eos:
            eos.update(int(x) for x in gen_eos)
        self.eos_ids = eos
        self.qcap = _QueryCapture(model)
        self.device = next(model.parameters()).device

    # ------------------------------------------------------------------ helpers
    def _forward(self, ids, cache, start_pos):
        cur = cache.get_seq_length() if cache is not None else 0
        L = ids.shape[1]
        position_ids = torch.arange(start_pos, start_pos + L, device=ids.device).unsqueeze(0)
        cache_position = torch.arange(cur, cur + L, device=ids.device)
        out = self.model(
            input_ids=ids,
            past_key_values=cache,
            use_cache=True,
            position_ids=position_ids,
            cache_position=cache_position,
            logits_to_keep=1,
        )
        return out.logits[:, -1, :], out.past_key_values

    def _evict(self, cache, positions, budget, policy, state):
        for layer in range(self.num_layers):
            k_full = cache.key_cache[layer]
            v_full = cache.value_cache[layer]
            n = k_full.shape[2]
            if n <= budget:
                continue
            k = k_full[0]
            v = v_full[0]
            queries = self.qcap.queries(layer) if getattr(policy, "needs_queries", False) else None
            # The policy sees copies: nothing it does to them can reach the real cache.
            try:
                idx = policy.select(layer, k.clone(), v.clone(), positions[layer].clone(), budget, queries=queries)
            except PolicyViolation:
                raise
            except Exception as exc:  # any failure inside the policy fails the run
                raise PolicyViolation(f"policy.select raised {type(exc).__name__}: {exc}") from exc
            if not torch.is_tensor(idx) or idx.dtype not in _INT_DTYPES:
                raise PolicyViolation("policy.select must return an integer tensor of indices")
            idx = idx.to(device=k.device, dtype=torch.long)
            if idx.dim() == 1:
                idx = idx.unsqueeze(0).expand(self.num_kv_heads, -1)
            if tuple(idx.shape) != (self.num_kv_heads, budget):
                raise PolicyViolation(
                    f"policy.select returned shape {tuple(idx.shape)}, expected "
                    f"({self.num_kv_heads}, {budget}) (exactly `budget` entries per KV head)"
                )
            srt, _ = torch.sort(idx, dim=1)
            bad = (srt[:, 0] < 0) | (srt[:, -1] >= n)
            if budget > 1:
                bad = bad | (srt[:, 1:] <= srt[:, :-1]).any(dim=1)
            state["bad"] |= bad.any()
            srt = srt.clamp_(0, n - 1)
            gi = srt.unsqueeze(-1).expand(-1, -1, k.shape[-1])
            cache.key_cache[layer] = torch.gather(k, 1, gi).unsqueeze(0)
            cache.value_cache[layer] = torch.gather(v, 1, gi).unsqueeze(0)
            positions[layer] = torch.gather(positions[layer], 1, srt)
            state["evictions"] += 1

    def _append_positions(self, positions, start, length):
        new = torch.arange(start, start + length, device=self.device).unsqueeze(0).expand(self.num_kv_heads, -1)
        for layer in range(self.num_layers):
            positions[layer] = new.clone() if positions[layer] is None else torch.cat([positions[layer], new], dim=1)

    # ------------------------------------------------------------------ main loop
    @torch.no_grad()
    def generate(self, input_ids, max_new_tokens, budget=None, policy=None, stop_at_newline=False):
        """Greedy block-wise generation. budget=None means no eviction (full KV)."""
        if budget is not None and policy is None:
            raise ValueError("a budget needs a policy")
        if policy is not None and hasattr(policy, "reset"):
            try:
                policy.reset(
                    num_layers=self.num_layers,
                    num_kv_heads=self.num_kv_heads,
                    head_dim=self.head_dim,
                    num_heads=self.num_heads,
                )
            except Exception as exc:
                raise PolicyViolation(f"policy.reset raised {type(exc).__name__}: {exc}") from exc
        self.qcap.enabled = bool(policy is not None and getattr(policy, "needs_queries", False))
        state = {"bad": torch.zeros((), dtype=torch.bool, device=self.device), "evictions": 0}
        T = input_ids.shape[1]
        cache = DynamicCache()
        positions = [None] * self.num_layers
        logits = None
        max_after_evict = 0
        for s in range(0, T, self.block_size):
            e = min(s + self.block_size, T)
            logits, cache = self._forward(input_ids[:, s:e], cache, s)
            self._append_positions(positions, s, e - s)
            if budget is not None and cache.get_seq_length() > budget:
                self._evict(cache, positions, budget, policy, state)
            max_after_evict = max(max_after_evict, max(c.shape[2] for c in cache.key_cache))
        generated = []
        for t in range(max_new_tokens):
            nxt = int(torch.argmax(logits, dim=-1)[0])
            if nxt in self.eos_ids:
                break
            generated.append(nxt)
            if stop_at_newline:
                text = self.tokenizer.decode(generated, skip_special_tokens=True).lstrip("\n")
                if "\n" in text:
                    break
            if t == max_new_tokens - 1:
                break
            pos = T + t
            logits, cache = self._forward(torch.tensor([[nxt]], device=self.device), cache, pos)
            self._append_positions(positions, pos, 1)
            if budget is not None and cache.get_seq_length() > budget:
                self._evict(cache, positions, budget, policy, state)
            max_after_evict = max(max_after_evict, max(c.shape[2] for c in cache.key_cache))
        if bool(state["bad"].item()):
            raise PolicyViolation(
                "policy.select returned out-of-range or duplicate indices (each KV head must "
                "keep exactly `budget` distinct entries)"
            )
        if budget is not None and max_after_evict > budget:
            raise PolicyViolation(f"cache held {max_after_evict} entries after eviction > budget {budget}")
        self.qcap.enabled = False
        return {
            "token_ids": generated,
            "prediction": self.tokenizer.decode(generated, skip_special_tokens=True),
            "prompt_tokens": int(T),
            "generated_tokens": len(generated),
            "eviction_calls": state["evictions"],
            "max_cache_after_eviction": int(max_after_evict),
        }
