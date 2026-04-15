# Research Direction

## Research Problem
This paper addresses the problem of KV cache eviction for long-context LLM inference in resource-constrained environments. When running LLMs on long documents, the KV cache grows linearly with input length and can exceed available memory. The question is: which tokens should be kept in the cache, and which evicted, to maximize task accuracy?

## Direction
Future work in this gym should improve training-free cache-management decisions for block-wise long-context inference while keeping the same model, data, decoding settings, and cache budgets. The goal is to retain enough useful context to preserve task quality without relaxing the memory constraint.

## Approach Scope
The scientist should focus on improving KV cache eviction decisions. They may:
- Design new training-free token-retention criteria
- Change how retention scores are aggregated across cache entries, heads, or layers
- Combine cache-content signals with position-based or recency-based constraints
- Adapt the allocation of cache budget across prompt and generation phases
- Optimize runtime or memory overhead without changing the evaluation protocol

## Out of Bounds
- Using materialized full-prompt attention matrices that violate the block-wise memory constraint
- Using learned eviction policies that require training or task-specific supervision
- Using models other than Qwen2.5-1.5B-Instruct class (1.5B parameter range)
- Fine-tuning or modifying model weights
- Evaluating on datasets other than LongBench
- Changing the block-wise processing paradigm (block size B=128 is the evaluation standard)
