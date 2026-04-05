# Paper's Method

## Key Contribution

KEYDIFF is a training-free KV cache eviction method that selects which tokens to retain in the KV cache based on key similarity (cosine similarity between cached key vectors and their mean). The insight is that keys with low cosine similarity to the mean (i.e., geometrically distinctive keys) tend to receive higher attention scores.

## Approach

KEYDIFF operates as follows during block-wise inference:

1. After processing each block, compute the anchor vector as the mean of all cached keys:
   ```
   anchor = mean(cached_keys)
   ```
2. Compute cosine similarity between each cached key and the anchor:
   ```
   score_i = cos_similarity(key_i, anchor)
   ```
3. Keep the N tokens with the **lowest** cosine similarity scores (most distinctive from the mean).

The efficient O(N) variant avoids computing the full pairwise similarity matrix.

KEYDIFF also supports a sliding window extension where a percentage of the cache budget is reserved for recent tokens.

## Main Claims

- KEYDIFF outperforms attention-based eviction methods (H2O, TOVA, SnapKV) on LongBench
- With 8K cache budget: ≤0.04% accuracy drop from non-evicting baseline
- With 6K cache budget: ~1.5% accuracy drop (33% KV cache reduction)
- Up to 30% lower inference latency than attention-based eviction methods
- Works with FlashAttention (doesn't require materializing attention weights)
