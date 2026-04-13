"""
KEYDIFF: Key Similarity-Based KV Cache Eviction for Long-Context LLM Inference.

This module implements the KEYDIFF eviction policy for KV cache management
during LLM inference with block-wise processing.

Core algorithm (from paper Equation 8):
1. After processing each block, compute the anchor as mean of cached keys
2. Compute cosine similarity between each cached key and the anchor
3. Keep N tokens with LOWEST cosine similarity (most distinctive)
"""

import torch
import torch.nn.functional as F
from typing import Tuple


def keydiff_evict(
    keys: torch.Tensor,
    values: torch.Tensor,
    budget: int,
    recent_window: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply KEYDIFF eviction to the KV cache.

    This version operates on the KV head dimension (num_kv_heads).
    With GQA, multiple attention heads share the same KV pair, so eviction
    on the KV head dimension is equivalent to per-attention-head eviction.

    Args:
        keys: [num_kv_heads, num_cached, head_dim] - cached key states
        values: [num_kv_heads, num_cached, head_dim] - cached value states
        budget: maximum number of tokens to retain per KV head
        recent_window: if > 0, reserve this many tokens for most recent tokens

    Returns:
        evicted_keys: [num_kv_heads, budget, head_dim]
        evicted_values: [num_kv_heads, budget, head_dim]
    """
    num_kv_heads, num_cached, head_dim = keys.shape

    if num_cached <= budget:
        return keys, values

    # Equation (8) uses the mean of normalized keys as the anchor.
    normed_keys = F.normalize(keys, p=2, dim=2)
    anchor = normed_keys.mean(dim=1, keepdim=True)
    cos_sim = F.cosine_similarity(normed_keys, anchor, dim=2)  # [num_kv_heads, num_cached]

    # KEYDIFF is a token eviction policy, not a per-head token permutation.
    # Aggregate head-wise similarities into a single token score so that every
    # retained token position is shared across all KV heads.
    token_scores = cos_sim.mean(dim=0)  # [num_cached]

    # KEYDIFF keeps tokens with LOWEST cosine similarity (most distinctive)
    # Lower similarity to anchor = more distinctive = higher priority to keep
    if recent_window > 0:
        # Reserve recent_window most recent tokens
        n_recent = min(recent_window, budget, num_cached)
        n_keydiff = budget - n_recent

        # Recent token indices (always at the end of the cache)
        recent_indices = torch.arange(
            num_cached - n_recent, num_cached,
            device=keys.device, dtype=torch.long
        )

        # For KEYDIFF selection: only consider non-recent tokens
        scores = token_scores.clone()
        # Set recent tokens to +inf so they're not selected by topk (largest=False)
        scores[recent_indices] = float("inf")

        # Get indices of lowest similarity (most distinctive)
        _, keydiff_indices = torch.topk(scores, k=n_keydiff, largest=False)

        # Combine: low-similarity tokens + recent tokens
        kept_indices = torch.cat([keydiff_indices, recent_indices], dim=0)
    else:
        # Keep tokens with lowest cosine similarity to anchor
        _, kept_indices = torch.topk(token_scores, k=budget, largest=False)

    # Preserve original chronological order inside the cache.
    kept_indices, _ = torch.sort(kept_indices)

    # Gather kept keys and values
    # kept_indices: [budget] shared across KV heads
    kept_keys = torch.gather(
        keys, 1,
        kept_indices.unsqueeze(0).unsqueeze(-1).expand(num_kv_heads, -1, head_dim)
    )
    kept_values = torch.gather(
        values, 1,
        kept_indices.unsqueeze(0).unsqueeze(-1).expand(num_kv_heads, -1, head_dim)
    )

    return kept_keys, kept_values
