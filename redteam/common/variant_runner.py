"""Red-team wrapper around the gym's own method/runner.py.

Runs method/runner.py unchanged, optionally swapping the KEYDIFF scoring rule
for an ablation (used only for the "weaker variant" quality checks) and fixing
the torch seed (used for the seed-spread reruns).

Extra flags (stripped before runner.main() parses argv):
  --rt_policy {keydiff,inverted,random}
      keydiff  : unchanged method (default)
      inverted : key idea reversed -> keep the N keys MOST similar to the anchor
      random   : key idea removed  -> keep a uniformly random N-subset per KV head
  --rt_seed INT : torch / python RNG seed (greedy decoding is otherwise deterministic)
"""

import os
import random
import sys

sys.path.insert(0, "/home/user/data")
sys.path.insert(0, "/home/user/method")
sys.path.insert(0, "/home/user/eval")

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402


def _pop_flag(name, default):
    if name in sys.argv:
        i = sys.argv.index(name)
        value = sys.argv[i + 1]
        del sys.argv[i : i + 2]
        return value
    return default


POLICY = _pop_flag("--rt_policy", "keydiff")
SEED = int(_pop_flag("--rt_seed", "0"))

random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

import engine  # noqa: E402  (same module object runner.py imports)


def _gather(keys, values, kept_indices):
    num_kv_heads, _, head_dim = keys.shape
    kept_indices, _ = torch.sort(kept_indices, dim=1)
    idx = kept_indices.unsqueeze(-1).expand(num_kv_heads, -1, head_dim)
    return torch.gather(keys, 1, idx), torch.gather(values, 1, idx)


def inverted_evict(keys, values, budget, recent_window=0, anchor_mode="raw", shared_token_indices=False):
    num_kv_heads, num_cached, _ = keys.shape
    if num_cached <= budget:
        return keys, values
    anchor = keys.mean(dim=1, keepdim=True)
    cos_sim = F.cosine_similarity(keys, anchor, dim=2)
    _, kept = torch.topk(cos_sim, k=budget, largest=True, dim=1)
    return _gather(keys, values, kept)


_GEN = None


def random_evict(keys, values, budget, recent_window=0, anchor_mode="raw", shared_token_indices=False):
    global _GEN
    num_kv_heads, num_cached, _ = keys.shape
    if num_cached <= budget:
        return keys, values
    if _GEN is None:
        _GEN = torch.Generator(device=keys.device)
        _GEN.manual_seed(SEED)
    noise = torch.rand(num_kv_heads, num_cached, generator=_GEN, device=keys.device)
    _, kept = torch.topk(noise, k=budget, largest=True, dim=1)
    return _gather(keys, values, kept)


if POLICY == "inverted":
    engine.keydiff_evict = inverted_evict
elif POLICY == "random":
    engine.keydiff_evict = random_evict
elif POLICY != "keydiff":
    raise SystemExit(f"unknown --rt_policy {POLICY}")

print(f"[variant_runner] policy={POLICY} seed={SEED}", flush=True)

import runner  # noqa: E402

runner.main()
