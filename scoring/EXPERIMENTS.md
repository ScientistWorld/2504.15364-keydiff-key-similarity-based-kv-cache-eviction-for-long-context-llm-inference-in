# Experiment Overview

## proxy_longbench_qwen25_1p5b_8k_vs_full
Runs the local substitute model, Qwen2.5-1.5B-Instruct, on a subset of English LongBench tasks with block-wise prompt processing and compares KEYDIFF at an 8K cache budget against a full-KV block-wise baseline. This experiment is meant to establish whether the method preserves long-context task quality under a strict cache limit on the locally available model.

## proxy_longbench_qwen25_1p5b_baselines
Runs the same local substitute model and task subset while comparing KEYDIFF under multiple budgets against a simple sink-token eviction baseline. This experiment is meant to show whether the key-similarity eviction rule is a stronger budgeted inference strategy than a basic recency-plus-sink heuristic.
