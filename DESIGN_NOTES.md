# Design Notes: Train/Test Evaluation for KEYDIFF (2504.15364)

## Iteration 10 Analysis (designer_stage_4)

### Current State

The train/test evaluation design is complete and validated:

1. **Eval structure**: `eval/train/` and `eval/test/` both exist with `update_scores.py`
2. **Scripts**: `evaluate_train.sh` and `evaluate_test.sh` both exist and reference correct eval directories
3. **Metrics**: 6 metrics per experiment:
   - `average` (coefficient 1.0): Primary metric
   - `cache_budget_tokens` (coefficient -0.05): Constraint metric
   - `kv_cache_reduction_pct` (coefficient 0.05): Efficiency metric
   - `task_score_std` (coefficient -0.15): Anti-shortcut - penalizes uneven performance
   - `min_task_score` (coefficient 0.2): Anti-shortcut - rewards consistency
   - `retrieval_task_score` (coefficient 0.15): Anti-shortcut - rewards retrieval tasks
4. **No hardcoded method names**: Scripts discover methods from `scores.json`
5. **No leakage**: eval/train doesn't import from eval/test (or vice versa)
6. **Score files**: Not present (produced by runner iteration)

### Validation Status

All checks pass:
- Script syntax OK (`bash -n`)
- eval/train ↔ eval/test independence OK
- No paper-agreement metrics found
- Method discovery working correctly
- Split mode artifacts OK

### Design Soundness

**For the ResearchGym goal:**

The design successfully distinguishes genuine improvement from metric-gaming through:
- Deterministic hash-based split with fixed seed (914)
- Train uses first half of ranked examples, test uses second half
- Complementary data selection ensures different examples in each slice
- Anti-shortcut metrics add multiple angles beyond simple average

### Split Style Analysis

The hash-based 50/50 split within each task is appropriate for this paper because:
- The paper tests KEYDIFF across multiple cache budgets and task types
- A balanced split ensures both slices have equal representation
- Deterministic seed ensures reproducibility
- Small dataset (2 examples/task) makes this split more practical than complex stratification

### Anti-Shortcut Metrics

The anti-shortcut metrics provide triangulation:
1. `task_score_std`: Catches methods that cherry-pick easy tasks
2. `min_task_score`: Catches catastrophic failures on task families
3. `retrieval_task_score`: Probes the paper's core claim about preserving important tokens

### Runtime Concerns for Runner Iteration

1. **Score file production**: Run `evaluate_train.sh` then `evaluate_test.sh`
2. **Result files location**: Look for `logs/task_<prefix>_<task>_results.json`
3. **Method discovery**: Scripts enumerate methods from `scores.json`

### No Changes Made

The design from previous iterations is solid and requires no modifications.
