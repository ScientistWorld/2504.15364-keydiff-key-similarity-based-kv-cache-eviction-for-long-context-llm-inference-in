# Reproduction Milestones

**Current: method_runs**

**Pending: Submitting comprehensive GPU evaluation job**

## Progress Log

### [2026-04-10 17:00] - method_runs
- KEYDIFF implementation: keydiff.py (anchor-based cosine similarity eviction)
- KEYDIFFEngine: block-wise inference with eviction (engine.py)
- Runner: method/runner.py with LongBench evaluation
- Real LongBench data downloaded (~350MB, 16 tasks, 200 examples each)
- Data loader: data/longbench_loader.py (JSONL-based, no datasets dependency)
- Full KV baseline: baseline/full_kv_runner.py
- Sink baseline: implemented in engine.py (sink_evict)

### [2026-04-10 18:24] - method_runs (fix iteration)
- Fixed sink_evict() dimension broadcasting bug in engine.py
- Fixed output filename mismatch in baseline_eval.py
- Fixed run.sh to use `--eviction sink` for sink baseline
- All eviction functions tested and passing

### [2026-04-10 23:11] - method_runs (audit iteration)
- Fixed eval/baseline_eval.py to use local JSONL data (was using load_dataset which needs internet)
- Verified KEYDIFF algorithm matches paper's Equation 8 (efficient variant with anchor-based cosine similarity)
- Verified eviction logic in engine.py: eviction after each block during prefilling, after each token during generation
- Verified all metric computations (ROUGE, F1, acc, count) match LongBench standard
- GPU job submitted with 10 LongBench tasks (10 ex/task, 128 tokens) for comprehensive evaluation

### [2026-04-11 01:28] - method_runs (submit iteration)
- Container confirmed valid (container.sif exists, 1.4GB)
- All dependencies verified: data, model, scripts, eval pipeline
- Re-submitting GPU job for KEYDIFF evaluation
- Will evaluate KEYDIFF vs Full KV vs Sink at 8K and 6K budgets
- Core claim: KEYDIFF 8K within 0.04% of Full KV baseline
