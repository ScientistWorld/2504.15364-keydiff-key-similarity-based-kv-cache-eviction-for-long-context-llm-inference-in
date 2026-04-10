# Experiment Overview

## longbench_qwen_8k
Evaluates KV cache eviction methods on the LongBench benchmark using Qwen2.5-1.5B-Instruct with block-wise prompt processing (B=128) and 8K cache budget. This is the paper's primary evaluation setting. The goal is to maintain accuracy close to the full KV baseline while using a bounded cache budget.

## synthetic_distinctive_token
Tests whether the KV cache eviction method correctly preserves task-critical tokens in long documents. Synthetic examples embed distinctive tokens in repeated-pattern documents; the model's ability to identify the correct distinctive token tests whether eviction keeps important tokens and evicts redundant ones.
