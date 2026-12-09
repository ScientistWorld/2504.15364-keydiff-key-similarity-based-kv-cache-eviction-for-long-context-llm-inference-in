"""KEYDIFF eviction policy (the reproduced method).

Paper: "KEYDIFF: Key Similarity-Based KV Cache Eviction for Long-Context LLM Inference in
Resource-Constrained Environments" (arXiv 2504.15364), Section 3.2.

For every layer and KV head, after each prompt block (B=128) and each generated token,
when the cache holds n > N entries:
  1. anchor  = mean of the cached keys                     (Eq. 8 with the raw-key anchor
                                                             mu(K) the paper uses for all of
                                                             its LongBench results, Table 15)
  2. score_i = cos(k_i, anchor)
  3. keep the N entries with the LOWEST score (most distinctive keys); evict the rest.
No attention scores are used. Each KV head keeps its own set of tokens.

Interface used by the evaluator (eval/*/engine.py): `make_policy()` returns an object with
    select(layer, keys, values, positions, budget, queries=None) -> LongTensor [kv_heads, budget]
and optionally `needs_queries` (bool) and `reset(**model_dims)`.
"""

import torch
import torch.nn.functional as F


class KeyDiffPolicy:
    needs_queries = False

    def reset(self, **dims):
        pass

    def select(self, layer, keys, values, positions, budget, queries=None):
        k = keys.float()                                   # [kv_heads, n, d]
        anchor = k.mean(dim=1, keepdim=True)               # [kv_heads, 1, d]
        score = F.cosine_similarity(k, anchor, dim=-1)     # [kv_heads, n]
        return torch.topk(score, k=budget, dim=1, largest=False).indices


def make_policy():
    return KeyDiffPolicy()
