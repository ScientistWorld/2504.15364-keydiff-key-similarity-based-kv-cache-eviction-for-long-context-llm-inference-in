# Experiment Overview

## proxy_longbench_qwen25_1p5b_8k_vs_full
Runs the local substitute model on all supported English LongBench tasks in this workspace with block-wise prompt processing and compares an 8K-budget method against a full-KV block-wise baseline. This experiment establishes whether long-context task quality is preserved under a strict cache limit on the locally available model.

## proxy_longbench_qwen25_1p5b_baselines
Runs the same local substitute model and task set while comparing budgeted cache-management strategies under matched model, decoding, and block-size settings. This experiment checks whether the reproduced method outperforms the simple same-budget `sink_8k` baseline and whether it remains useful at the tighter `keydiff_6k` budget point.
