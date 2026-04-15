# Experiment Overview

## proxy_longbench_qwen25_1p5b_8k_vs_full
Runs the local substitute model on all supported English LongBench tasks in this workspace with block-wise prompt processing and compares an 8K-budget method against a full-KV block-wise baseline. This experiment establishes whether long-context task quality is preserved under a strict cache limit on the locally available model.

## proxy_longbench_qwen25_1p5b_baselines
Runs the same local substitute model and task set while comparing budgeted cache-management strategies under matched model, decoding, block-size, and cache-budget settings. This experiment checks whether the reproduced method remains useful under a tighter budget and whether it outperforms a simple same-budget baseline.
