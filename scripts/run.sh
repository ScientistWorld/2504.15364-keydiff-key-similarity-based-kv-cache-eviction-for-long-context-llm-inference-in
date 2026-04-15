#!/bin/bash
# CPU packaging validation job.
#
# This job does not rerun GPU inference. It verifies that the container setup
# installs/imports the runtime packages and that the checked-in result files
# still satisfy the benchmark scoring contract.

set -e

cd /home/user
export PYTHONPATH="/home/user/lib/python3.12/site-packages:${PYTHONPATH}"

echo "=== Runtime imports ==="
python3.12 - <<'PY'
import torch
import transformers
import huggingface_hub
import safetensors
import numpy
import tqdm

print("torch", torch.__version__)
print("transformers", transformers.__version__)
print("huggingface_hub", huggingface_hub.__version__)
print("safetensors", safetensors.__version__)
print("numpy", numpy.__version__)
print("tqdm", tqdm.__version__)
PY

echo ""
echo "=== Syntax checks ==="
bash -n environment/setup.sh scripts/evaluate.sh scripts/download.sh scripts/reproduce.sh scripts/method.sh scripts/baseline.sh
python3.12 -m py_compile \
    method/keydiff.py \
    method/engine.py \
    method/runner.py \
    eval/update_scores.py \
    eval/longbench_metrics.py

echo ""
echo "=== Score validation ==="
bash /home/user/scripts/evaluate.sh
python3.12 /home/user/validate.py --compare

echo ""
echo "CPU packaging validation complete."
