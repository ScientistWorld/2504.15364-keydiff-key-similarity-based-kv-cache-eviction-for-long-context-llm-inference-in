# Evaluation Targets

## Primary: proxy_longbench_qwen25_1p5b_8k_vs_full
Evaluate block-wise LongBench inference on the local substitute model, Qwen2.5-1.5B-Instruct, using the official LongBench metrics on the benchmark's 0-100 scale.
- **Metric**: `average` across all supported English LongBench tasks in this workspace
- **Scored constraint**: `cache_budget_tokens=8192` for the budgeted method
- **Tracked diagnostics**: `kv_cache_reduction_pct`, `task_score_std`, `min_task_score`, and `retrieval_task_score` remain in the score files for analysis, but only `task_score_std` currently has a nonzero scoring coefficient in the proxy rubric
- **Target**: the budgeted method should remain close to the full-KV block-wise baseline while respecting the fixed cache budget

## Primary: proxy_longbench_qwen25_1p5b_baselines
Compare bounded-cache methods and baselines under the same block-wise protocol.
- **Metric**: `average` across all supported English LongBench tasks in this workspace
- **Constraint**: identical model, identical task set, identical block size (`B=128`), greedy decoding, and fixed cache budgets
- **Tracked diagnostics**: `kv_cache_reduction_pct`, `task_score_std`, `min_task_score`, and `retrieval_task_score` are logged for inspection; the scorer currently uses `average`, `cache_budget_tokens`, and a small penalty on `task_score_std`
- **Target**: `keydiff_8k` should outperform `sink_8k` at the same 8K cache budget, and the additional `keydiff_6k` point should remain competitive under the tighter budget

## Paper Reference Context
`scoring/reference.json` also records the paper's Llama 3.2-3B-Instruct Table 1 numbers and reference-only context for comparison, but those entries are not local evaluation targets unless a future run actually reproduces them and writes matching entries to `scoring/scores.json`.
