# Research Direction

## Research Problem
This paper addresses the problem of KV cache eviction for long-context LLM inference in resource-constrained environments. When running LLMs on long documents, the KV cache grows linearly with input length and can exceed available memory. The question is: which tokens should be kept in the cache, and which evicted, to maximize task accuracy?

## Core Contribution
The paper's novelty is KEYDIFF: a training-free KV cache eviction method that selects which tokens to retain based on the cosine similarity between cached key vectors and their mean (anchor). The insight is that geometrically distinctive keys (low similarity to the mean) receive higher attention scores, making key similarity a proxy for token importance. KEYDIFF operates during block-wise inference without requiring access to attention weights, enabling FlashAttention compatibility.

## Approach Scope
The scientist should focus on improving KV cache eviction decisions. They may:
- Design new eviction criteria based on key geometry (e.g., different similarity metrics, anchor selection strategies)
- Modify how KEYDIFF scores are computed or aggregated across heads/layers
- Combine key similarity with other eviction signals (e.g., position-based, content-based)
- Improve the sliding window extension (e.g., adaptive window sizing)
- Optimize the per-head vs global eviction strategy

## Out of Bounds
- Using attention scores or attention weights as the primary eviction signal (this defeats the purpose — KEYDIFF's advantage is being attention-free)
- Replacing the key similarity approach with a fundamentally different eviction paradigm (e.g., learned eviction policies)
- Using models other than Qwen2.5-1.5B-Instruct class (1.5B parameter range)
- Fine-tuning or modifying model weights
- Evaluating on datasets other than LongBench
- Changing the block-wise processing paradigm (block size B=128 is the evaluation standard)
