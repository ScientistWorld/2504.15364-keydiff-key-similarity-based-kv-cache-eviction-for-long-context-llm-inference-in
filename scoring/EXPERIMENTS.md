# Experiment Overview

## proxy_longbench_qwen25_1p5b_8k_vs_full
Runs the local substitute model, Qwen2.5-1.5B-Instruct, on all supported English LongBench tasks in this workspace with block-wise prompt processing and compares KEYDIFF at an 8K cache budget against a full-KV block-wise baseline. This experiment is meant to establish whether the method preserves long-context task quality under a strict cache limit on the locally available model.

## proxy_longbench_qwen25_1p5b_baselines
Runs the same local substitute model and task set while comparing KEYDIFF against a simple sink-token eviction baseline under the same cache budget. This experiment is meant to show whether the key-similarity eviction rule is a stronger budgeted inference strategy than a basic recency-plus-sink heuristic.

## proxy_longbench_qwen25_1p5b_keydiff_variants
Runs the same local substitute model and task set while comparing implementation variants that preserve the same key-similarity objective and cache budget. This experiment is meant to diagnose which cache-position and retention conventions give stable long-context generation without changing the benchmark task or relaxing the memory constraint.

## paper_longbench_llama32_3b_budget_sweep
Records the paper's LongBench accuracy targets for the proposed method under several cache budgets on Llama 3.2-3B-Instruct. This reference experiment establishes the expected accuracy-versus-memory tradeoff that future agents should try to approach or improve.

## paper_longbench_llama32_3b_8k_baselines
Records the paper's 8K-budget LongBench comparison against full KV and competing eviction policies on Llama 3.2-3B-Instruct. This reference experiment defines the main quality target and the baseline methods that the local proxy benchmark is designed to approximate.
