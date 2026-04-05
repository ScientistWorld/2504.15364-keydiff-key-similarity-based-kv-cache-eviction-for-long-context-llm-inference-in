# Evaluation

How success is measured. Describe only the metrics, targets, and evaluation procedure.

## Metrics

- **Per-task accuracy/F1**: Task-specific metrics (exact match, ROUGE, etc.) computed per LongBench dataset
- **Average score**: Mean of per-task scores across all tasks in the benchmark
- Higher is better for all metrics

## Baselines and Targets

The paper reports the following key reference points on LongBench (average score across tasks, higher is better):

**Llama 3.2-3B-Instruct (English subset, B=128 block size):**
- Full KV cache (no eviction): ~45.87 average
- KEYDIFF 8K budget: ~45.78 average
- KEYDIFF 6K budget: ~45.27 average
- KEYDIFF 4K budget: ~43.67 average
- KEYDIFF 2K budget: ~38.14 average
- SnapKV 8K: ~44.96
- TOVA 8K: ~43.21
- H2O 8K: ~33.46
- Sink 8K: ~41.97

**Llama 3.1-8B-Instruct (English subset, B=128):**
- Full KV cache: ~49.20 average
- KEYDIFF 8K: ~49.03 average
- SnapKV 8K: ~48.06
- TOVA 8K: ~47.09

## Evaluation Protocol

1. Use the LongBench benchmark (bilingual multi-task suite)
2. Process prompts using block-wise inference with block size B=128 for prompt processing
3. Apply the eviction policy after each block to keep at most N tokens in the KV cache
4. Use greedy decoding (temperature=0) for generation
5. Score each task using the default LongBench evaluation metrics
6. Report per-task scores and average across tasks
7. Cache budgets: 2K (2048), 4K (4096), 6K (6144), 8K (8192) tokens
8. Experiments should be run on GPU (A100), similar setup to paper
