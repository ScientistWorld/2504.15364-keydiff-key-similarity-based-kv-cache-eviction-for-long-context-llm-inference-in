#!/bin/bash
# Train/dev evaluation. Runs with no arguments.
#
# Same protocol as the hidden test, on the visible train split
# (data/longbench_train_ids.json, data/downloads/longbench/data/): runs method/policy.py
# through the evaluator-owned engine (eval/train/engine.py) at every cache budget of
# eval/train/config.json and writes scoring/scores_train.json. Needs a GPU.
#
# To try another policy file without replacing method/policy.py:
#   KVEVAL_POLICY_FILE=method/my_policy.py KVEVAL_OUT=scoring/my_train.json bash scripts/evaluate_train.sh
set -euo pipefail
cd /home/user
export HF_HOME="${HF_HOME:-/dev/shm/hf_home}"
export CUDA_MODULE_LOADING=LAZY
python3 /home/user/eval/train/evaluate.py
echo ""
cat "${KVEVAL_OUT:-/home/user/scoring/scores_train.json}"
