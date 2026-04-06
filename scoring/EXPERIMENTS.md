# Experiment Overview

## qwen25_1.5b_longbench_b128
Evaluates KV cache eviction methods on the LongBench benchmark using Qwen2.5-1.5B-Instruct with block-wise prompt processing (B=128). This is the paper's primary evaluation setting. The goal is to maintain accuracy close to the full KV baseline while using a bounded cache budget.

## synthetic_token_preservation
Tests whether the KV cache eviction method correctly preserves task-critical tokens in long documents. Synthetic examples embed distinctive tokens in repeated-pattern documents; the model's ability to identify the correct distinctive token tests whether eviction keeps important tokens and evicts redundant ones.

## keydiff_anchor_ablation
Tests whether the choice of anchor vector (mean, pairwise, median) significantly impacts KEYDIFF performance. From the paper's ablation study (Table 15), anchor choice has minimal impact.
