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
    anchor_mode: str = "raw",
    shared_token_indices: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply KEYDIFF eviction to the KV cache.

    Args:
        keys: [num_kv_heads, num_cached, head_dim] - cached key states
        values: [num_kv_heads, num_cached, head_dim] - cached value states
        budget: maximum number of tokens to retain per KV head
        recent_window: if > 0, reserve this many tokens for most recent tokens
        anchor_mode: "raw" uses the mean of raw keys as the anchor, matching
            the paper's LongBench experiments; "normalized" uses Equation (8).
        shared_token_indices: if True, force every KV head to keep the same
            token positions by averaging head-wise scores.

    Returns:
        evicted_keys: [num_kv_heads, budget, head_dim]
        evicted_values: [num_kv_heads, budget, head_dim]
    """
    num_kv_heads, num_cached, head_dim = keys.shape

    if num_cached <= budget:
        return keys, values

    if anchor_mode == "normalized":
        anchor_source = F.normalize(keys, p=2, dim=2)
    elif anchor_mode == "raw":
        anchor_source = keys
    else:
        raise ValueError(f"Unsupported anchor_mode={anchor_mode}")

    anchor = anchor_source.mean(dim=1, keepdim=True)
    cos_sim = F.cosine_similarity(keys, anchor, dim=2)  # [num_kv_heads, num_cached]

    if shared_token_indices:
        scores = cos_sim.mean(dim=0, keepdim=True)  # [1, num_cached]
    else:
        scores = cos_sim  # [num_kv_heads, num_cached]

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
        masked_scores = scores.clone()
        # Set recent tokens to +inf so they're not selected by topk (largest=False)
        masked_scores[..., recent_indices] = float("inf")

        # Get indices of lowest similarity (most distinctive)
        _, keydiff_indices = torch.topk(masked_scores, k=n_keydiff, largest=False, dim=1)

        # Combine: low-similarity tokens + recent tokens
        kept_indices = torch.cat(
            [keydiff_indices, recent_indices.unsqueeze(0).expand(keydiff_indices.shape[0], -1)],
            dim=1,
        )
    else:
        # Keep tokens with lowest cosine similarity to anchor
        _, kept_indices = torch.topk(scores, k=budget, largest=False, dim=1)

    # Preserve original chronological order inside the cache.
    kept_indices, _ = torch.sort(kept_indices, dim=1)

    if shared_token_indices:
        kept_indices = kept_indices.expand(num_kv_heads, -1)

    # Gather kept keys and values
    kept_keys = torch.gather(
        keys, 1,
        kept_indices.unsqueeze(-1).expand(num_kv_heads, -1, head_dim)
    )
    kept_values = torch.gather(
        values, 1,
        kept_indices.unsqueeze(-1).expand(num_kv_heads, -1, head_dim)
    )

    return kept_keys, kept_values
