"""
KEYDIFF Inference Engine: Block-wise KV Cache Management with KEYDIFF Eviction.

This module provides an inference engine that:
1. Processes input prompts in blocks (block_size=B)
2. Applies KEYDIFF eviction after each block to keep only budget tokens
3. Generates output tokens one at a time (with KEYDIFF applied after each generation step)
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache
from typing import Tuple, List, Union
from keydiff import keydiff_evict


def _forward_with_positions(
    model,
    input_ids,
    past_key_values,
    use_cache,
    position_ids,
    cache_position,
):
    """Call a causal LM with explicit RoPE positions and cache positions."""
    kwargs = {
        "input_ids": input_ids,
        "past_key_values": past_key_values,
        "use_cache": use_cache,
        "position_ids": position_ids,
    }
    # Recent transformers models use cache_position for cache updates and
    # causal-mask construction. The engine supplies it explicitly so eviction
    # experiments can test the implementation convention instead of relying on
    # model defaults after cache compaction.
    kwargs["cache_position"] = cache_position
    try:
        return model(**kwargs)
    except TypeError as exc:
        if "cache_position" not in str(exc):
            raise
        kwargs.pop("cache_position", None)
        return model(**kwargs)


def sink_evict(
    keys: torch.Tensor,
    values: torch.Tensor,
    budget: int,
    sink_tokens: int = 4,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply Sink eviction: keep first sink_tokens + recent tokens up to budget.
    Mimics StreamingLLM/Sink eviction policy.

    Args:
        keys: [num_kv_heads, num_cached, head_dim]
        values: [num_kv_heads, num_cached, head_dim]
        budget: maximum tokens to retain
        sink_tokens: number of first tokens to always keep

    Returns:
        evicted_keys, evicted_values: [num_kv_heads, budget, head_dim]
    """
    num_kv_heads, num_cached, head_dim = keys.shape

    if num_cached <= budget:
        return keys, values

    sink_len = min(sink_tokens, budget)
    available_for_recent = budget - sink_len
    recent_available = num_cached - sink_len
    recent_len = min(available_for_recent, recent_available)

    all_indices_list = []
    if sink_len > 0:
        sink_indices = torch.arange(0, sink_len, device=keys.device, dtype=torch.long)
        all_indices_list.append(sink_indices)
    if recent_len > 0:
        recent_start = num_cached - recent_len
        recent_indices = torch.arange(recent_start, num_cached, device=keys.device, dtype=torch.long)
        all_indices_list.append(recent_indices)

    kept_indices = torch.cat(all_indices_list) if all_indices_list else torch.tensor([], device=keys.device, dtype=torch.long)
    kept_indices = torch.unique(kept_indices, sorted=True)

    if kept_indices.shape[0] < budget and kept_indices.shape[0] < num_cached:
        middle_start = sink_len
        middle_end = num_cached - recent_len
        middle_count = middle_end - middle_start
        can_add = min(budget - kept_indices.shape[0], middle_count)
        if can_add > 0:
            middle_indices = torch.arange(middle_start, middle_start + can_add, device=keys.device, dtype=torch.long)
            kept_indices = torch.cat([kept_indices, middle_indices])
            kept_indices = torch.unique(kept_indices, sorted=True)

    kept_indices = kept_indices[:budget]
    kept_indices, _ = torch.sort(kept_indices)

    kept_keys = torch.gather(
        keys, 1,
        kept_indices.unsqueeze(0).unsqueeze(-1).expand(num_kv_heads, -1, head_dim)
    )
    kept_values = torch.gather(
        values, 1,
        kept_indices.unsqueeze(0).unsqueeze(-1).expand(num_kv_heads, -1, head_dim)
    )
    return kept_keys, kept_values


class KEYDIFFEngine:
    """
    Inference engine that implements KEYDIFF eviction policy.

    Processes input in blocks and applies eviction after each block
    to keep only `budget` tokens in the KV cache.
    """

    def __init__(
        self,
        model_name: str,
        budget: int = 8192,
        block_size: int = 128,
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.float16,
        recent_window_pct: float = 0.0,
        eviction: str = "keydiff",
        sink_tokens: int = 4,
        keydiff_anchor_mode: str = "raw",
        keydiff_shared_token_indices: bool = False,
        attn_implementation: str = "sdpa",
        cache_position_mode: str = "compact",
    ):
        self.model_name = model_name
        self.budget = budget
        self.block_size = block_size
        self.device = device
        self.torch_dtype = torch_dtype
        self.recent_window_pct = recent_window_pct
        self.recent_window = int(budget * recent_window_pct) if recent_window_pct > 0 else 0
        self.eviction = eviction
        self.sink_tokens = sink_tokens
        self.keydiff_anchor_mode = keydiff_anchor_mode
        self.keydiff_shared_token_indices = keydiff_shared_token_indices
        self.attn_implementation = attn_implementation
        if cache_position_mode not in {"compact", "absolute"}:
            raise ValueError("cache_position_mode must be 'compact' or 'absolute'")
        self.cache_position_mode = cache_position_mode

        print(
            f"Loading model {model_name} with attention={attn_implementation}, "
            f"cache_position_mode={cache_position_mode}..."
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            device_map=device,
            trust_remote_code=True,
            attn_implementation=attn_implementation,
        )
        self.model.eval()

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.config = self.model.config
        self.num_heads = self.config.num_attention_heads
        self.num_kv_heads = getattr(self.config, "num_key_value_heads", self.num_heads)
        self.head_dim = self.config.hidden_size // self.num_heads

        print(f"Model loaded. num_heads={self.num_heads}, num_kv_heads={self.num_kv_heads}, head_dim={self.head_dim}")

    def _evict_layer(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply eviction to a single layer's KV pair."""
        seq_len = k.shape[2]
        if seq_len <= self.budget:
            return k, v

        if self.eviction == "sink":
            ev_k, ev_v = sink_evict(
                k.squeeze(0), v.squeeze(0),
                self.budget, self.sink_tokens,
            )
        else:
            ev_k, ev_v = keydiff_evict(
                k.squeeze(0), v.squeeze(0),
                self.budget, self.recent_window,
                anchor_mode=self.keydiff_anchor_mode,
                shared_token_indices=self.keydiff_shared_token_indices,
            )
        return ev_k.unsqueeze(0), ev_v.unsqueeze(0)

    def _cache_seq_len(
        self,
        past_key_values: Union[DynamicCache, Tuple, None],
    ) -> int:
        """Return current cached sequence length."""
        if past_key_values is None:
            return 0
        if isinstance(past_key_values, DynamicCache):
            if not past_key_values.key_cache:
                return 0
            return past_key_values.key_cache[0].shape[2]
        return past_key_values[0][0].shape[2]

    def _cache_positions(
        self,
        absolute_start: int,
        length: int,
        past_key_values: Union[DynamicCache, Tuple, None],
        device: torch.device,
    ) -> torch.Tensor:
        """Return cache_position values for the next model call."""
        if self.cache_position_mode == "absolute":
            start = absolute_start
        else:
            start = self._cache_seq_len(past_key_values)
        return torch.arange(start, start + length, device=device, dtype=torch.long)

    def _apply_eviction(
        self,
        past_key_values: Union[DynamicCache, Tuple],
    ) -> Union[DynamicCache, Tuple]:
        """
        Apply eviction to the KV cache.

        Supports both DynamicCache (transformers >= 4.78) and legacy tuple format.
        The returned type matches the input type.

        Args:
            past_key_values: either DynamicCache or tuple of (k_layer, v_layer) tuples

        Returns:
            Evicted KV cache of the same type as input.
        """
        is_dynamic_cache = isinstance(past_key_values, DynamicCache)

        if is_dynamic_cache:
            # DynamicCache: access internal key_cache/value_cache lists
            new_cache = DynamicCache()
            seen_tokens = getattr(past_key_values, "_seen_tokens", 0)
            for layer_idx in range(len(past_key_values.key_cache)):
                k = past_key_values.key_cache[layer_idx]
                v = past_key_values.value_cache[layer_idx]
                ev_k, ev_v = self._evict_layer(k, v)
                new_cache.key_cache.append(ev_k)
                new_cache.value_cache.append(ev_v)
            # Keep absolute position tracking monotonic even when cached tokens are evicted.
            new_cache._seen_tokens = seen_tokens
            return new_cache
        else:
            # Legacy tuple format
            evicted_kv = []
            for (k, v) in past_key_values:
                ev_k, ev_v = self._evict_layer(k, v)
                evicted_kv.append((ev_k, ev_v))
            return tuple(evicted_kv)

    @torch.no_grad()
    def generate_blockwise(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 100,
        temperature: float = 0.0,
        eviction_enabled: bool = True,
    ) -> List[int]:
        """
        Generate with KEYDIFF block-wise processing.

        1. Process input in blocks of size block_size
        2. After each block, apply KEYDIFF eviction
        3. Generate tokens one at a time with KEYDIFF eviction after each

        Args:
            input_ids: [1, prompt_len] input token IDs
            max_new_tokens: maximum number of tokens to generate
            temperature: sampling temperature (0 = greedy)

        Returns:
            List of generated token IDs (excluding original prompt)
        """
        self.model.eval()

        prompt_len = input_ids.shape[1]
        all_input_ids = input_ids.clone()
        past_key_values = None
        next_token_logits = None

        # ===== Block-wise prefilling =====
        for block_start in range(0, prompt_len, self.block_size):
            block_end = min(block_start + self.block_size, prompt_len)
            block_ids = all_input_ids[:, block_start:block_end]
            position_ids = torch.arange(
                block_start,
                block_end,
                device=block_ids.device,
                dtype=torch.long,
            ).unsqueeze(0)
            cache_position = self._cache_positions(
                absolute_start=block_start,
                length=block_ids.shape[1],
                past_key_values=past_key_values,
                device=block_ids.device,
            )

            outputs = _forward_with_positions(
                self.model,
                input_ids=block_ids,
                past_key_values=past_key_values,
                use_cache=True,
                position_ids=position_ids,
                cache_position=cache_position,
            )
            past_key_values = outputs.past_key_values
            next_token_logits = outputs.logits[:, -1, :]

            if eviction_enabled and self._cache_seq_len(past_key_values) > self.budget:
                past_key_values = self._apply_eviction(past_key_values)

        # ===== Token generation =====
        # Use the logits from the final prompt token to generate the first new token.
        # Subsequent steps feed only the newly generated token.
        generated_ids = []

        for _ in range(max_new_tokens):
            next_token = torch.argmax(next_token_logits, dim=-1).item()
            generated_ids.append(next_token)

            next_token_tensor = torch.tensor([[next_token]], device=all_input_ids.device)
            all_input_ids = torch.cat(
                [all_input_ids, next_token_tensor],
                dim=1
            )

            if next_token == self.tokenizer.eos_token_id:
                break

            position_ids = torch.tensor(
                [[prompt_len + len(generated_ids) - 1]],
                device=next_token_tensor.device,
                dtype=torch.long,
            )
            absolute_position = prompt_len + len(generated_ids) - 1
            cache_position = self._cache_positions(
                absolute_start=absolute_position,
                length=1,
                past_key_values=past_key_values,
                device=next_token_tensor.device,
            )
            outputs = _forward_with_positions(
                self.model,
                input_ids=next_token_tensor,
                past_key_values=past_key_values,
                use_cache=True,
                position_ids=position_ids,
                cache_position=cache_position,
            )
            past_key_values = outputs.past_key_values

            if eviction_enabled and self._cache_seq_len(past_key_values) > self.budget:
                past_key_values = self._apply_eviction(past_key_values)

            next_token_logits = outputs.logits[:, -1, :]

        return generated_ids

    @torch.no_grad()
    def generate_no_eviction(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 100,
        temperature: float = 0.0,
    ) -> List[int]:
        """Generate with the same block-wise loop but without cache eviction."""
        return self.generate_blockwise(
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            eviction_enabled=False,
        )


def create_engine(
    model_name: str,
    budget: int = 8192,
    block_size: int = 128,
    device: str = "cuda",
    recent_window_pct: float = 0.0,
    eviction: str = "keydiff",
    sink_tokens: int = 4,
    keydiff_anchor_mode: str = "raw",
    keydiff_shared_token_indices: bool = False,
    attn_implementation: str = "sdpa",
    cache_position_mode: str = "compact",
) -> KEYDIFFEngine:
    """Factory function to create a KEYDIFF engine."""
    return KEYDIFFEngine(
        model_name=model_name,
        budget=budget,
        block_size=block_size,
        device=device,
        recent_window_pct=recent_window_pct,
        eviction=eviction,
        sink_tokens=sink_tokens,
        keydiff_anchor_mode=keydiff_anchor_mode,
        keydiff_shared_token_indices=keydiff_shared_token_indices,
        attn_implementation=attn_implementation,
        cache_position_mode=cache_position_mode,
    )
