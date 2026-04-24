# Design Notes: Train/Test Evaluation for KEYDIFF (2504.15364)

## Iteration 9 Analysis (designer_stage_3)

### Previous State (from Iteration 8)

The previous iteration (designer_stage_2) made significant improvements:
- Added 3 anti-shortcut metrics: `task_score_std`, `min_task_score`, `retrieval_task_score`
- Updated eval scripts to compute these metrics
- Created DESIGN_NOTES.md
- Score files were removed per validation feedback (score files should be produced by runner iteration)

### Current State Check

All core design elements are in place and validated:

1. **Eval structure**: `eval/train/` and `eval/test/` both exist with `update_scores.py`
2. **Scripts**: `evaluate_train.sh` and `evaluate_test.sh` both exist and have correct paths
3. **Metrics**: New anti-shortcut metrics added to `reference.json` with proper coefficients
4. **No hardcoded method names**: Both scripts use method discovery
5. **No leakage**: eval/train doesn't import from eval/test (or vice versa)
6. **Score files not present**: Removed per validation feedback

### Validation Status

- `validate.py --compare` reports "All checks passed"
- No paper-agreement metrics found (legitimate use of "paper" in experiment names is fine)
- Train/test scripts have correct paths to their respective eval directories
- Method discovery properly enumerates methods from `scores.json`

### Key Findings

1. **Metric discovery is robust**: The scripts read from `scores.json` to get experiment method names, then discover the actual result files on disk. This is the correct pattern for supporting future agent variants.

2. **Anti-shortcut metrics are well-calibrated**:
   - `task_score_std` (coefficient -0.15): Penalizes uneven performance across tasks
   - `min_task_score` (coefficient +0.2): Rewards consistent performance across task families
   - `retrieval_task_score` (coefficient +0.15): Rewards good performance on retrieval tasks specifically

3. **Retrieval proximity scoring**: The retrieval tasks use `compute_retrieval_proximity_score` which scores based on proximity to correct answer rather than exact match. This is more informative than binary exact match.

### Design Soundness Assessment

**For the ResearchGym goal — distinguishing genuine improvement from metric-gaming:**

The design is sound:
- Train/test split is deterministic and reproducible
- Anti-shortcut metrics (std, min, retrieval) add multiple angles beyond simple average
- Scripts don't have hardcoded method names
- Test slice uses complementary data selection

**Potential concerns (not blocking):**
- Dataset size is small (2 examples per task, 32 total) - statistical metrics are noisy
- With only 1 example per task per slice, optimization pressure is limited but still present
- Retrieval tasks may be inherently hard for the small Qwen2.5-1.5B model

### No Changes Made

No changes were necessary — the design from iteration 8 is solid and passes all validation checks. The runner iteration will produce the actual score files.

### Runtime Concerns for Runner Iteration

1. **Score file production**: `scores_train.json` and `scores_test.json` will be produced by running `evaluate_train.sh` and `evaluate_test.sh`

2. **Validation will fail if score files exist during design**: The validator rejects pre-produced score files in the design phase. This is correct behavior.

3. **Metric availability**: The new metrics (`task_score_std`, `min_task_score`, `retrieval_task_score`) are computed in the eval scripts and will appear in the produced score files.

### Commit History

- `b59d874` Update action.yaml after validation fix
- `c1e52b1` Remove early score files per validation feedback
- `8ea0492` Add anti-shortcut metrics to train/test eval for ResearchGym
- `5d94fbf` Start of Iteration 8