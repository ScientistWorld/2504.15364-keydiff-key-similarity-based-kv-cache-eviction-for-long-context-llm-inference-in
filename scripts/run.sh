#!/bin/bash
set -e

cd /home/user

# Verify packages exist in /dev/shm
if [ ! -d "/dev/shm/python-packages" ]; then
    echo "ERROR: /dev/shm/python-packages not found!"
    exit 1
fi

# Add packages from lib directory
export PYTHONPATH="/home/user/lib/python3.12/site-packages:/dev/shm/python-packages:$PYTHONPATH"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-/dev/shm/hf_datasets}"
export HF_HOME="${HF_HOME:-/dev/shm/hf_home}"

# Verify key packages are accessible
python3 -c "import torch; print(f'torch {torch.__version__}')" || { echo "ERROR: torch not found"; exit 1; }
python3 -c "import transformers; print(f'transformers {transformers.__version__}')" || { echo "ERROR: transformers not found"; exit 1; }

# Parameters (override via environment variables)
MODEL="${MODEL:-/home/user/shared/models/Qwen2.5-1.5B-Instruct}"
BUDGET="${BUDGET:-8192}"
BLOCK_SIZE="${BLOCK_SIZE:-128}"
MAX_EXAMPLES="${MAX_EXAMPLES:-5}"

mkdir -p /home/user/logs

echo "=========================================="
echo "KEYDIFF Evaluation Job"
echo "Model: $MODEL"
echo "Budget: $BUDGET"
echo "Block size: $BLOCK_SIZE"
echo "Max examples: ${MAX_EXAMPLES:-all}"
echo "=========================================="

# Run synthetic test with KEYDIFF eviction
echo ""
echo "=== Running KEYDIFF (with eviction) ==="
python3 /home/user/method/synthetic_runner.py \
    --model "$MODEL" \
    --budget "$BUDGET" \
    --block_size "$BLOCK_SIZE" \
    --max_examples "$MAX_EXAMPLES" \
    --max_new_tokens 32 \
    --tasks "narrativeqa,qasper,multifieldqa_en,hotpotqa,musique,gov_report,qmsum,samsum"

# Run synthetic test WITHOUT eviction (full KV baseline)
echo ""
echo "=== Running Full KV (no eviction) baseline ==="
python3 /home/user/method/synthetic_runner.py \
    --model "$MODEL" \
    --budget "$BUDGET" \
    --block_size "$BLOCK_SIZE" \
    --max_examples "$MAX_EXAMPLES" \
    --max_new_tokens 32 \
    --baseline \
    --tasks "narrativeqa,qasper,multifieldqa_en,hotpotqa,musique,gov_report,qmsum,samsum"

echo ""
echo "=== Computing scores ==="
python3 /home/user/eval/compute_scores.py

echo ""
echo "Results:"
cat /home/user/scoring/scores.json
