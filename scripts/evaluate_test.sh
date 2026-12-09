#!/bin/bash
# Hidden-test evaluation. Runs with no arguments.
#
# Runs the eviction policy in method/policy.py through the evaluator-owned block-wise
# engine (eval/test/engine.py) on the held-out long-prompt LongBench examples in
# eval/test/data/, at every cache budget of eval/test/config.json, scores the outputs
# against answers it loads only after generation, and writes scoring/scores_test.json
# (submission + evaluator-owned full-KV and Sink baselines). Needs a GPU; uses every
# visible GPU.
set -euo pipefail
cd /home/user
export HF_HOME="${HF_HOME:-/dev/shm/hf_home}"
export CUDA_MODULE_LOADING=LAZY
python3 /home/user/eval/test/evaluate.py
echo ""
cat /home/user/scoring/scores_test.json
