# Evaluation

## Metrics

- **Per-task accuracy/F1**: Task-specific metrics (exact match, ROUGE, etc.) computed per LongBench dataset
- **Average score**: Mean of per-task scores across all tasks in the benchmark
- **Cache budget**: Maximum number of KV entries retained during block-wise inference
- **KV-cache reduction**: Percent reduction relative to the full-cache reference budget used in the same experiment
- Higher is better for task scores and cache reduction; lower is better for cache budget when quality is held fixed

## Baselines and Targets

The paper reports the following key reference points on LongBench (average score across tasks, higher is better). Method names here identify reference rows only; the reusable evaluation protocol accepts any method that writes the expected result files.

**Llama 3.2-3B-Instruct (English subset, B=128 block size):**
- Full KV cache (no eviction): ~45.87 average
- Proposed 8K budget method: ~45.78 average
- Proposed 6K budget method: ~45.27 average
- Proposed 4K budget method: ~43.67 average
- Proposed 2K budget method: ~38.14 average
- SnapKV 8K: ~44.96
- TOVA 8K: ~43.21
- H2O 8K: ~33.46
- Sink 8K: ~41.97

**Llama 3.1-8B-Instruct (English subset, B=128):**
- Full KV cache: ~49.20 average
- Proposed 8K budget method: ~49.03 average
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
8. Report both quality and cache-budget constraint metrics in `scoring/scores.json`
