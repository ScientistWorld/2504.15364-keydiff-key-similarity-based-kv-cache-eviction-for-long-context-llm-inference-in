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

    # Compute per-KV-head anchor: mean of all cached keys in that head
    # Shape: [num_kv_heads, 1, head_dim]
    anchor = keys.mean(dim=1, keepdim=True)

    # Normalize keys for cosine similarity
    # Shape: [num_kv_heads, num_cached, 1]
    key_norms = torch.norm(keys, dim=2, keepdim=True).clamp(min=1e-8)

    # Shape: [num_kv_heads, 1, 1]
    anchor_norm = torch.norm(anchor, dim=2, keepdim=True).clamp(min=1e-8)

    # Cosine similarity: [num_kv_heads, num_cached]
    # anchor: [num_kv_heads, 1, head_dim] -> squeeze to [num_kv_heads, head_dim]
    # keys: [num_kv_heads, num_cached, head_dim]
    # Dot product via broadcasting: [num_kv_heads, num_cached, head_dim] * [num_kv_heads, 1, head_dim]
    # key_norms: [num_kv_heads, num_cached, 1] -> squeeze -> [num_kv_heads, num_cached]
    # anchor_norm: scalar per head -> broadcast to [num_kv_heads, 1] then to [num_kv_heads, num_cached]
    dot = torch.sum(keys * anchor.squeeze(1).unsqueeze(1), dim=2)  # [num_kv_heads, num_cached]
    kn = key_norms.squeeze(-1)  # [num_kv_heads, num_cached]
    an = anchor_norm.squeeze(-1).squeeze(-1)  # [num_kv_heads]
    cos_sim = dot / (kn * an.unsqueeze(-1) + 1e-8)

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
        scores = cos_sim.clone()
        # Set recent tokens to +inf so they're not selected by topk (largest=False)
        scores[:, recent_indices] = float('inf')

        # Get indices of lowest similarity (most distinctive)
        _, keydiff_indices = torch.topk(scores, k=n_keydiff, dim=1, largest=False)

        # Combine: low-similarity tokens + recent tokens
        kept_indices = torch.cat([keydiff_indices, recent_indices.unsqueeze(0).expand(num_kv_heads, -1)], dim=1)
    else:
        # Keep tokens with lowest cosine similarity to anchor
        _, kept_indices = torch.topk(cos_sim, k=budget, dim=1, largest=False)

    # Preserve original chronological order inside the cache.
    kept_indices, _ = torch.sort(kept_indices, dim=1)

    # Gather kept keys and values
    # kept_indices: [num_kv_heads, budget]
    kept_keys = torch.gather(
        keys, 1,
        kept_indices.unsqueeze(-1).expand(-1, -1, head_dim)
    )
    kept_values = torch.gather(
        values, 1,
        kept_indices.unsqueeze(-1).expand(-1, -1, head_dim)
    )

    return kept_keys, kept_values
