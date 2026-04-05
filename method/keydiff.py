"""
KEYDIFF: Key Similarity-Based KV Cache Eviction for Long-Context LLM Inference.

This module implements the KEYDIFF eviction policy for KV cache management
during LLM inference with block-wise processing.

Core algorithm:
1. After processing each block, compute the anchor as mean of cached keys
2. Compute cosine similarity between each cached key and the anchor
3. Keep N tokens with LOWEST cosine similarity (most distinctive)
"""

import torch
import torch.nn as nn
import math
from typing import List, Tuple, Optional, Dict, Any


def keydiff_evict(
    keys: torch.Tensor,
    values: torch.Tensor,
    budget: int,
    recent_window: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply KEYDIFF eviction to the KV cache.

    Args:
        keys: [num_heads, num_cached_tokens, head_dim] - cached key states
        values: [num_heads, num_cached_tokens, head_dim] - cached value states
        budget: maximum number of tokens to retain
        recent_window: if > 0, reserve this many tokens for most recent tokens

    Returns:
        evicted_keys: [num_heads, budget, head_dim]
        evicted_values: [num_heads, budget, head_dim]
    """
    num_heads, num_cached, head_dim = keys.shape

    if num_cached <= budget:
        return keys, values

    # Compute the anchor vector: mean of all cached keys (unnormalized)
    # The paper notes that using unnormalized keys works well in practice
    anchor = keys.mean(dim=1, keepdim=True)  # [num_heads, 1, head_dim]

    # Compute cosine similarity between each key and the anchor
    # cos_sim(key_i, anchor) = (key_i · anchor) / (||key_i|| * ||anchor||)
    key_norms = torch.norm(keys, dim=2, keepdim=True).clamp(min=1e-8)  # [num_heads, num_cached, 1]
    anchor_norm = torch.norm(anchor, dim=2, keepdim=True).clamp(min=1e-8)  # [num_heads, 1, 1]

    cos_sim = torch.sum(keys * anchor.squeeze(1), dim=2, keepdim=True) / (key_norms.squeeze(2).unsqueeze(-1) * anchor_norm.squeeze(2).unsqueeze(-1))
    # cos_sim: [num_heads, num_cached, 1]

    # KEYDIFF keeps tokens with LOWEST cosine similarity (most distinctive)
    # Lower similarity = higher score for retention
    eviction_scores = cos_sim.squeeze(-1)  # [num_heads, num_cached]

    if recent_window > 0:
        # Reserve recent_window most recent tokens
        n_recent = min(recent_window, budget, num_cached)
        n_keydiff = budget - n_recent

        # Keys to keep: recent tokens + low-similarity tokens
        recent_indices = torch.arange(num_cached - n_recent, num_cached, device=keys.device)

        # For KEYDIFF selection, consider only non-recent tokens
        non_recent_mask = torch.ones(num_cached, dtype=torch.bool, device=keys.device)
        non_recent_mask[recent_indices] = False
        non_recent_scores = eviction_scores.clone()
        non_recent_scores[~non_recent_mask.unsqueeze(0).expand_as(non_recent_scores)] = float('-inf')

        # Get indices of lowest similarity scores
        _, top_indices = torch.topk(non_recent_scores, k=n_keydiff, dim=1, largest=False)

        # Combine recent and KEYDIFF indices
        kept_indices = torch.cat([recent_indices.unsqueeze(0).expand(num_heads, -1), top_indices], dim=1)
    else:
        # Keep tokens with lowest cosine similarity to anchor
        _, kept_indices = torch.topk(eviction_scores, k=budget, dim=1, largest=False)

    # Gather kept keys and values
    # handled_indices: [num_heads, budget]
    kept_keys = torch.gather(keys, 1, kept_indices.unsqueeze(-1).expand(-1, -1, head_dim))
    kept_values = torch.gather(values, 1, kept_indices.unsqueeze(-1).expand(-1, -1, head_dim))

    return kept_keys, kept_values


def efficient_keydiff_evict_per_head(
    keys: torch.Tensor,
    values: torch.Tensor,
    budget: int,
    recent_window: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Per-head version: compute anchor per head and evict per head independently.
    This is more aligned with how real models work (different heads have different key distributions).
    """
    num_heads, num_cached, head_dim = keys.shape

    if num_cached <= budget:
        return keys, values

    # Compute per-head anchor (mean of keys in that head)
    anchor = keys.mean(dim=1, keepdim=True)  # [num_heads, 1, head_dim]

    # Cosine similarity per head
    key_norms = torch.norm(keys, dim=2, keepdim=True).clamp(min=1e-8)
    anchor_norm = torch.norm(anchor, dim=2, keepdim=True).clamp(min=1e-8)

    # Dot product with anchor
    dot_prod = (keys * anchor).sum(dim=2)  # [num_heads, num_cached]
    cos_sim = dot_prod / (key_norms.squeeze(-1) * anchor_norm.squeeze(-1).squeeze(-1) + 1e-8)

    if recent_window > 0:
        n_recent = min(recent_window, budget, num_cached)
        n_keydiff = budget - n_recent

        recent_indices = torch.arange(num_cached - n_recent, num_cached, device=keys.device)
        recent_mask = torch.zeros_like(cos_sim, dtype=torch.bool)
        recent_mask[:, recent_indices] = True

        # For KEYDIFF: only consider non-recent
        scores = cos_sim.clone()
        scores[recent_mask] = float('-inf')

        _, keydiff_indices = torch.topk(scores, k=n_keydiff, dim=1, largest=False)
        kept_indices = torch.cat([recent_indices.unsqueeze(0).expand(num_heads, -1), keydiff_indices], dim=1)
    else:
        _, kept_indices = torch.topk(cos_sim, k=budget, dim=1, largest=False)

    # Gather
    kept_keys = torch.gather(keys, 1, kept_indices.unsqueeze(-1).expand(-1, -1, head_dim))
    kept_values = torch.gather(values, 1, kept_indices.unsqueeze(-1).expand(-1, -1, head_dim))

    return kept_keys, kept_values
