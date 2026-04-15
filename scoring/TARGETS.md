# Evaluation Targets

## Primary: proxy_longbench_qwen25_1p5b_8k_vs_full
Evaluate block-wise LongBench inference on the local substitute model, Qwen2.5-1.5B-Instruct, using the official LongBench metrics on the benchmark's 0-100 scale.
- **Metric**: `average` across all supported English LongBench tasks in this workspace
- **Constraints**: `cache_budget_tokens=8192` for the budgeted method and `kv_cache_reduction_pct=75.0` relative to the 32K local full-KV baseline
- **Target**: the budgeted method should remain close to the full-KV block-wise baseline while respecting the fixed cache budget

## Primary: proxy_longbench_qwen25_1p5b_baselines
Compare bounded-cache methods and baselines under the same block-wise protocol.
- **Metric**: `average` across all supported English LongBench tasks in this workspace
- **Constraint**: identical model, identical task set, identical block size (`B=128`), greedy decoding, fixed cache budgets, and reported cache-reduction percentages
- **Target**: the 6K budgeted method should remain competitive under a tighter cache budget, and the 8K baseline provides a same-budget comparison for interpreting the primary 8K result

## Paper Reference Context
`scoring/reference.json` also records the paper's Llama 3.2-3B-Instruct Table 1 numbers and reference-only context for comparison, but those entries are not local evaluation targets unless a future run actually reproduces them and writes matching entries to `scoring/scores.json`.
