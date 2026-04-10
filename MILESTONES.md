# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-04-10 17:00] - method_runs
- KEYDIFF implementation: keydiff.py (anchor-based cosine similarity eviction)
- KEYDIFFEngine: block-wise inference with eviction (engine.py)
- Runner: method/runner.py with LongBench evaluation
- Real LongBench data downloaded (~350MB, 16 tasks, 200 examples each)
- Synthetic distinctive-token data as fallback
- Data loader: data/longbench_loader.py (JSONL-based, no datasets dependency)
- Full KV baseline: baseline/full_kv_runner.py
- Sink baseline: implemented in eval/baseline_eval.py
- GPU job submitted to test KEYDIFF on real LongBench data

### [2026-04-10 17:17] - method_runs (fix iteration)
- Fixed reference.json validation errors (removed invalid 'note' fields)
- Fixed EXPERIMENTS.md experiment name mismatch
- Verified validator passes all checks
- Implementation verified: KEYDIFF algorithm correct, data loads correctly, model accessible
- Re-validated KEYDIFF eviction logic: anchor-based cosine similarity, block-wise processing, per-layer eviction

### [2026-04-10 18:24] - method_runs (sink eviction fix iteration)
- Fixed sink_evict() dimension broadcasting bug in engine.py
- Fixed output filename mismatch in baseline_eval.py (task_sink_... not sink_task_...)
- Fixed run.sh to use `--eviction sink` instead of calling KEYDIFF runner for sink baseline
- Added `--eviction` argument to runner.py supporting both keydiff and sink modes
- All eviction functions tested and passing
- GPU job submitted with KEYDIFF + Full KV + Sink experiments on 8 LongBench tasks
