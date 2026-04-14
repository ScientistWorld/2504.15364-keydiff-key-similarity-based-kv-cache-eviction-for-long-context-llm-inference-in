# Evaluation Targets

## Primary: proxy_longbench_qwen25_1p5b_8k_vs_full
Evaluate block-wise LongBench inference on the local substitute model, Qwen2.5-1.5B-Instruct, using the official LongBench metrics on the benchmark's 0-100 scale.
- **Metric**: `average` across the evaluated English tasks
- **Constraints**: `cache_budget_tokens=8192` for KEYDIFF and `kv_cache_reduction_pct=75.0` relative to the 32K local full-KV baseline
- **Target**: KEYDIFF 8K should remain close to the full-KV block-wise baseline while respecting the fixed cache budget

## Primary: proxy_longbench_qwen25_1p5b_baselines
Compare KEYDIFF against simpler baselines under the same block-wise protocol.
- **Metric**: `average` across the evaluated English tasks
- **Constraint**: identical model, identical task subset, identical block size (`B=128`), greedy decoding, fixed cache budgets, and reported cache-reduction percentages
- **Target**: KEYDIFF 8K should outperform Sink 8K, and KEYDIFF 6K should remain competitive under a tighter budget

## Reference Only: paper_longbench_llama32_3b_budget_sweep
Paper target numbers from Llama 3.2-3B-Instruct, Table 1.
- **Metric**: `average`
- **Constraint**: `cache_budget_tokens` in {2048, 4096, 6144, 8192}, with the paper's reported cache-reduction regime
- **Target**: accuracy should degrade gracefully as the cache budget tightens

## Reference Only: paper_longbench_llama32_3b_8k_baselines
Paper target numbers from Llama 3.2-3B-Instruct, Table 1.
- **Metric**: `average`
- **Constraint**: fixed 8K cache budget, block size `B=128`, and about 23% KV-cache reduction for KEYDIFF relative to full KV in the paper setup
- **Target**: KEYDIFF should outperform H2O, TOVA, Sink, and SnapKV and stay near the full-KV baseline
