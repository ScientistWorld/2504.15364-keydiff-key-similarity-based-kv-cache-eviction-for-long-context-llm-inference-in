# Overview

- **Paper ID:** 2504.15364
- **Title:** KEYDIFF: Key Similarity-Based KV Cache Eviction for Long-Context LLM Inference in Resource-Constrained Environments
- **Domain:** LLM Inference / Efficient NLP
- **TL;DR:** KEYDIFF evicts KV cache entries based on key similarity to the mean, outperforming attention-based eviction methods while enabling FlashAttention compatibility.

## Short Summary

KV cache eviction policies determine which tokens to keep in memory during LLM inference on long contexts. KEYDIFF is a training-free method that evicts tokens with keys most similar to the mean key vector (most redundant), keeping distinctive tokens. This exploits the observation that geometrically distinctive keys receive higher attention scores. Under block-wise inference with strict cache budgets, KEYDIFF achieves near non-evicting baseline performance (≤0.04% drop at 8K budget) on LongBench, outperforming attention-based methods (H2O, TOVA, SnapKV) and reducing inference latency by up to 30%.

## Key Results

- **LongBench (Llama 3.2-3B, 8K cache, B=128):** KEYDIFF average ~45.78 vs Full ~45.87 (≤0.04% drop)
- **LongBench (Llama 3.2-3B, 6K cache, B=128):** KEYDIFF average ~45.27 vs Full ~45.87 (~1.5% drop, 33% compression)
- **KEYDIFF vs competitors:** Outperforms H2O, TOVA, SnapKV, Sink attention across most cache budgets
- **Latency:** Up to 30% TTFT reduction vs attention-based eviction methods
