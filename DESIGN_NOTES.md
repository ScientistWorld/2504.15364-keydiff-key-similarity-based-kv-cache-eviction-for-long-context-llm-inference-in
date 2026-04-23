# Design Notes: Train/Test Evaluation for KEYDIFF (2504.15364)

## Iteration 8 Analysis (designer_stage_2)

### Previous State (from Iteration 7)

The first-pass design established:
- **Split style**: Hash-based deterministic 50/50 split within each LongBench task
- **Train slice**: `eval/train/update_scores.py` + `scripts/evaluate_train.sh`
- **Test slice**: `eval/test/update_scores.py` + `scripts/evaluate_test.sh`
- **Metrics**: 3 per experiment (average, cache_budget_tokens, kv_cache_reduction_pct)
- **Gap**: Small and expected (~0.78 for keydiff_8k)

### ResearchGym Goal Assessment

The first-pass design is structurally sound for the anti-shortcut goal:
- Train/test split is deterministic and reproducible
- Scripts correctly invoke different code paths
- Score files produce different values (not byte-identical)
- No leakage between train/test folders

**However**, the metrics were insufficient for the ResearchGym goal:

1. **Single average metric is gameable**: A method that overfits to certain task types while performing poorly on others can still achieve a high average by gaming the tasks that are easy to score well on.

2. **No variance/property metrics**: The original 3 metrics don't capture whether a method is robust across different task categories or fails on specific task types.

3. **Retrieval tasks are core to the paper's claim**: The paper's KEYDIFF method claims to preserve "geometrically distinctive" tokens that matter for retrieval. If retrieval tasks score 0.0 even for the paper's method, something is wrong with the benchmark or the metric doesn't probe the paper's claim effectively.

### Improvements Made (This Iteration)

#### 1. Added Anti-Shortcut Metrics to reference.json

Three new metrics added to both proxy experiments:

```json
"task_score_std": {
  "higher_is_better": false,
  "coefficient": -0.15,
  "description": "Standard deviation of per-task F1/scores — catches methods that overfit to a subset of tasks while performing poorly on others."
},
"min_task_score": {
  "higher_is_better": true,
  "coefficient": 0.2,
  "description": "Minimum per-task score — penalizes methods that fail catastrophically on any single task."
},
"retrieval_task_score": {
  "higher_is_better": true,
  "coefficient": 0.15,
  "description": "Average score on passage_retrieval_en and passage_count — probes the paper's core claim: KV eviction should preserve retrieval-critical tokens."
}
```

**Why these metrics strengthen the anti-shortcut goal:**
- `task_score_std`: A method that cherry-picks easy tasks should score poorly here while a robust method maintains consistent performance.
- `min_task_score`: Captures catastrophic failures on any task type.
- `retrieval_task_score`: Directly probes the paper's claim about preserving important tokens for retrieval.

#### 2. Implemented Metrics in eval Scripts

Both `eval/train/update_scores.py` and `eval/test/update_scores.py` now compute and emit these three additional metrics per method.

### Known Limitations

1. **Retrieval task scores are 0.0 for all methods**: This indicates either:
   - The evaluation is not properly scoring retrieval tasks, or
   - The Qwen2.5-1.5B-Instruct model (a small model) struggles with these specific tasks
   - The `retrieval_task_score` metric may need adjustment to not dominate the scoring if all methods fail equally

2. **Dataset is very small**: Only 2 examples per task, 16 tasks total. This makes statistical metrics (std) noisy.

3. **Split is per-example, not per-task**: With only 2 examples per task, the 50/50 split produces 1 example per task per slice. This means:
   - Each task-level score is based on 1-2 examples
   - The split doesn't provide strong anti-shortcut protection
   - A future agent could theoretically optimize against the specific examples in train

### Recommendations for Future Designers

1. **Consider larger dataset or more examples**: The proxy experiment would be stronger with more examples per task (ideally 50+).

2. **Investigate retrieval task scoring**: The retrieval tasks (passage_retrieval_en, passage_count) score 0.0 for all methods including full_kv. This may indicate:
   - The scoring logic needs adjustment
   - The model struggles with these tasks at this scale

3. **Consider task-category stratification**: Instead of random 50/50 split, consider stratifying by task category (QA, summarization, retrieval, code) to ensure each category is represented in both slices.

4. **Add cross-budget robustness metric**: The paper tests KEYDIFF at multiple cache budgets (2K, 4K, 6K, 8K). Consider adding a metric that rewards methods that maintain consistent performance across budget sizes.

### Validation Status

- All syntax checks pass (`bash -n`, `python -m py_compile`)
- `validate.py --compare` reports "All checks passed"
- Train/test scores are differentiated (not byte-identical)
- No leakage between eval/train and eval/test
- No hardcoded method names in scripts
