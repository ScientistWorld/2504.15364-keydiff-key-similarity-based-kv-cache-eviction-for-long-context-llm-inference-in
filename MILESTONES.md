# Reproduction Milestones

**Current: method_runs**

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

### [2026-04-11 08:36] - method_runs (submit iteration)
- Fixed reference.json: corrected paper Table 1 values (was 42.71, should be 45.87 for Llama3.2-3B Full KV)
- Fixed Full KV baseline: now uses `--no_eviction` flag for proper no-eviction generation
- Added `--no_eviction` flag to runner.py
- Expanded evaluation: 20 ex/task × 13 tasks for comprehensive results
- Updated reproduce.sh with comprehensive end-to-end script
- GPU job submitted with KEYDIFF vs Full KV vs Sink at 8K and 6K budgets

### [2026-04-11 10:26] - method_runs (re-submit iteration)
- Previous job was aborted (container build shutdown)
- Re-submitted GPU job: Full KV, KEYDIFF 8K, KEYDIFF 6K, Sink 8K, Sink 6K
- Model: Qwen2.5-1.5B-Instruct, B=128, 13 tasks, 20 ex/task
- Expecting KEYDIFF 8K to be within 5% of Full KV baseline

### [2026-04-11 20:47] - method_runs (fix iteration)
- Job failed with: `No module named 'sympy'` when loading transformers/Qwen2
- sympy IS in /home/user/.local/lib/python3.12/site-packages (overlay)
- Root cause: `--cleanenv` in apptainer clears all env vars, PYTHONPATH not set in run.sh
- Fix: run.sh now explicitly sets PYTHONPATH and tests imports before running
- Re-submitting with debug output to verify package accessibility

### [2026-04-11 21:00] - method_runs (fix iteration 2)
- Debug output shows: transformers OK, torch OK, CUDA OK, sympy FAILED
- Root cause: sympy dist-info present but actual package files missing in lib/
- Fix: Added `sympy` to uv pip install in container.def and setup.sh
- Container will be rebuilt with sympy properly installed

### [2026-04-11 21:XX] - method_runs (resubmit)
- Installed sympy 1.14.0 directly into /home/user/lib/python3.12/site-packages via uv pip
- Verified all imports work: sympy, transformers, torch (no CUDA on login node)
- Verified KEYDIFF algorithm: keydiff_evict, sink_evict, generate_no_eviction all correct
- Verified LongBench data: 34 JSONL files, 200 ex/task, prompts ~127K chars (~30K tokens)
- Full KV baseline uses model.generate() without eviction (proper no-eviction baseline)
- Resubmitting GPU job: Full KV, KEYDIFF 8K, KEYDIFF 6K, Sink 8K, Sink 6K
- 13 LongBench tasks, 20 ex/task, Qwen2.5-1.5B-Instruct, B=128

### [2026-04-12 02:XX] - method_runs (resubmit iteration)
- Installed sympy 1.14.0 properly into overlay at /home/user/lib/python3.12/site-packages
- Verified all imports work locally: sympy, transformers, torch
- Updated run.sh with enhanced debug: checks sympy dir existence, __init__.py size, and import result
- Updated container.def to include sympy pip install in base image
- Submitting GPU job: Full KV, KEYDIFF 8K, KEYDIFF 6K, Sink 8K, Sink 6K
- 13 LongBench tasks, 20 ex/task, Qwen2.5-1.5B-Instruct, B=128

### [2026-04-12 06:XX] - method_runs (critical sympy fix)
- Identified ROOT CAUSE: sympy installed at /home/user/lib/python3.12/site-packages/ but this is NOT in Python's default sys.path. PYTHONPATH cleared by `--containall --cleanenv`, so torch subprocesses couldn't find sympy.
- Python's default site-packages: ['/usr/local/lib/python3.12/dist-packages', '/usr/lib/python3/dist-packages', '/usr/lib/python3.12/dist-packages']
- Fix: Install sympy and mpmath into /usr/local/lib/python3.12/dist-packages during container build (container.def %post). This dir IS in Python's default path, so ALL processes including torch subprocesses can find it.
- Also: setup.sh updated to be no-op (packages now built into container image)
- Submitting GPU job with rebuilt container
