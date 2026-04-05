# Problem Definition

What problem does this paper address? Write this so that someone with no knowledge of the paper can understand what needs to be solved and how success is measured.

## Research Question

When running large language models (LLMs) on long documents in memory-constrained environments (e.g., edge devices), the KV cache — which stores key-value states for all previously processed tokens — grows linearly with input length and can exceed available memory. How can we decide which cached tokens to evict (remove) while preserving the most important information for accurate generation?

## Why It Matters

LLM inference on resource-constrained devices (phones, edge hardware) cannot store all KV states for long contexts. KV cache eviction policies must make hard decisions about which tokens to keep with only partial context available. A better eviction policy means more accurate responses without increasing memory usage.

## Success Criteria

A successful KV cache eviction policy must:
1. Keep the cache size bounded (e.g., at most N tokens) throughout both prompt processing and token generation
2. Preserve tokens that are most important for the model's output accuracy
3. Work in a block-wise processing regime where the full prompt is not available at once
4. Outperform naive eviction baselines (random, keep-first, etc.) on long-context benchmarks

The evaluation should measure task accuracy (e.g., on LongBench multi-task benchmarks) under fixed cache budgets, comparing against:
- A non-evicting baseline (full KV cache)
- Other eviction methods (H2O, TOVA, SnapKV, StreamingLLM/Sink)
