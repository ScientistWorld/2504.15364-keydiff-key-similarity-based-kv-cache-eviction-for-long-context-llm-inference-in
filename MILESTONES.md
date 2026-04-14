# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-04-14 20:20] - method_runs
- KEYDIFF eviction and block-wise LongBench runner execute end-to-end in prior GPU jobs.
- Latest honest long-context run showed full KV is coherent but KEYDIFF collapsed, so `core_claim` is not yet supported.
- Patched the inference engine to keep absolute RoPE `position_ids` while using compact `cache_position` for causal-mask/cache bookkeeping after eviction.
- Next submitted job will re-run full KV, KEYDIFF 8K, KEYDIFF 6K, and Sink 8K on the focused Qwen2.5-1.5B LongBench proxy.

### [2026-04-14 20:25] - method_runs
- Audited the method/evaluation separation and confirmed `method/` implements block-wise KEYDIFF eviction while `eval/` does not import from `method/`.
- Added `kv_cache_reduction_pct` as an explicit memory constraint metric in reference and reproduced scoring.
- Expanded the next GPU run to include KEYDIFF with the paper's sliding-window extension in addition to raw KEYDIFF, 6K KEYDIFF, Sink, and full KV.

### [2026-04-14 20:38] - method_runs
- Current raw-anchor KEYDIFF diagnostics still showed collapse on early tasks, so `core_claim` remains unclaimed.
- Added an eager-attention option to materialize causal masks after cache compaction.
- Prepared a focused GPU job comparing shared-token KEYDIFF, per-head KEYDIFF diagnostic, shared-token sliding-window KEYDIFF, Sink, and full KV on the local LongBench proxy.

### [2026-04-14 21:04] - method_runs
- Environment setup timed out while installing optional metric dependencies before the job could start.
- Removed optional package installs from `environment/setup.sh` and added stdlib metric fallbacks so evaluation imports offline without `rouge`, `jieba`, or `fuzzywuzzy`.
- Re-submitting the same focused GPU diagnostic job.

## Stop Justification
- Not stopped; another GPU diagnostic job is being submitted to reach `core_claim`.
