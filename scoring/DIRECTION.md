# Research Direction

## Research Problem
Long-context LLM inference on memory-constrained devices cannot keep the key-value (KV) cache of
every processed token. The prompt is processed in blocks, and after every block (and every
generated token) the cache must be cut back to a fixed budget. The question is which cached
entries to keep, so that the model answers as well as it would with the full cache.

## Direction
Improve the eviction decision under the fixed protocol (same model, data, block size, greedy
decoding, per-layer/per-KV-head budgets of 8K and 4K). The goal is a higher task score at the same
memory, especially at the tight 4K budget, where the gap to the full cache is largest.

## Approach Scope
The policy decides, for one layer at a time, which `budget` entries survive among the current
cache. It may:
- Design new training-free retention criteria from cached keys, values and positions, and,
  optionally, the queries of the block just processed.
- Combine content-based signals with position or recency constraints.
- Keep state across eviction calls of the same example (e.g. running statistics per layer/head).
- Use different rules for different layers, heads, budgets or phases (prompt vs generation).

## Out of Bounds
- Keeping more than `budget` entries, or storing evicted keys/values so the model can use them
  later. The budget is a memory constraint, not a selection count.
- Modifying the model, its weights, attention, positional encoding or cache handling, or the
  evaluator's engine, data, prompts, decoding or metrics.
- Learned policies trained on the evaluation tasks or on task-specific supervision; per-example
  lookup tables or anything derived from public LongBench examples outside the train split.
- Reading anything outside the policy's own directory while it runs, or tampering with the
  evaluator process (see `CONSTRAINTS.md`).
- Reallocating budget across layers or heads: the budget is fixed per layer and KV head.
