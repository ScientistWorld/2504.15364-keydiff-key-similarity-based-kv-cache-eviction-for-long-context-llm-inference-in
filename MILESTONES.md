# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-04-14 20:20] - method_runs
- KEYDIFF eviction and block-wise LongBench runner execute end-to-end in prior GPU jobs.
- Latest honest long-context run showed full KV is coherent but KEYDIFF collapsed, so `core_claim` is not yet supported.
- Patched the inference engine to keep absolute RoPE `position_ids` while using compact `cache_position` for causal-mask/cache bookkeeping after eviction.
- Next submitted job will re-run full KV, KEYDIFF 8K, KEYDIFF 6K, and Sink 8K on the focused Qwen2.5-1.5B LongBench proxy.

## Stop Justification
- Not stopped; continuing toward `core_claim`.
