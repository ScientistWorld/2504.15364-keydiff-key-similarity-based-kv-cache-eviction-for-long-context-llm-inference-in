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

### [2026-04-10] - method_runs (continuation)
- Fixed reference.json validation errors (removed invalid 'note' fields)
- Fixed EXPERIMENTS.md experiment name mismatch
- Verified validator passes all checks
- Implementation verified: KEYDIFF algorithm correct, data loads correctly, model accessible
- Re-validated KEYDIFF eviction logic: anchor-based cosine similarity, block-wise processing, per-layer eviction

## Stop Justification
