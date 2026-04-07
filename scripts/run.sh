#!/bin/bash
set -e

cd /home/user

# Package setup - use lib site-packages which has all dependencies
export PYTHONPATH="/home/user/lib/python3.12/site-packages:$PYTHONPATH"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-/dev/shm/hf_datasets}"
export HF_HOME="${HF_HOME:-/dev/shm/hf_home}"

# Parameters
MODEL="${MODEL:-/home/user/shared/models/Qwen2.5-1.5B-Instruct}"
BUDGET="${BUDGET:-8192}"
BLOCK_SIZE="${BLOCK_SIZE:-128}"
MAX_EXAMPLES="${MAX_EXAMPLES:-3}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-32}"
TASKS="${TASKS:-narrativeqa,gov_report,samsum}"

mkdir -p /home/user/logs /home/user/scoring

echo "=========================================="
echo "KEYDIFF Smoke Test"
echo "Model: $MODEL"
echo "Budget: $BUDGET"
echo "Block size: $BLOCK_SIZE"
echo "Max examples: $MAX_EXAMPLES"
echo "Tasks: $TASKS"
echo "=========================================="

# Verify imports first
echo ""
echo "=== Verifying imports ==="
python3 -c "
import sys
sys.path.insert(0, '/home/user/lib/python3.12/site-packages')
sys.path.insert(0, '/home/user/method')
import torch; print(f'torch {torch.__version__}')
import transformers; print(f'transformers {transformers.__version__}')
import tokenizers; print(f'tokenizers {tokenizers.__version__}')
from keydiff import keydiff_evict
import torch
keys = torch.randn(2, 100, 64)
vals = torch.randn(2, 100, 64)
k, v = keydiff_evict(keys, vals, 50)
assert k.shape == (2, 50, 64), f'Bad shape: {k.shape}'
print('KEYDIFF eviction: OK')
from engine import KEYDIFFEngine
print('KEYDIFFEngine: OK')
print('All imports verified!')
"

# Run KEYDIFF on synthetic data (3 examples x 3 tasks)
echo ""
echo "=== Running KEYDIFF (with eviction) ==="
python3 /home/user/method/synthetic_runner.py \
    --model "$MODEL" \
    --budget "$BUDGET" \
    --block_size "$BLOCK_SIZE" \
    --max_examples "$MAX_EXAMPLES" \
    --max_new_tokens "$MAX_NEW_TOKENS" \
    --tasks "$TASKS"

# Run full KV baseline (no eviction)
echo ""
echo "=== Running Full KV (no eviction) baseline ==="
python3 /home/user/method/synthetic_runner.py \
    --model "$MODEL" \
    --budget "$BUDGET" \
    --block_size "$BLOCK_SIZE" \
    --max_examples "$MAX_EXAMPLES" \
    --max_new_tokens "$MAX_NEW_TOKENS" \
    --baseline \
    --tasks "$TASKS"

# Compute scores
echo ""
echo "=== Computing scores ==="
python3 /home/user/eval/compute_scores.py

echo ""
echo "=== Results ==="
if [ -f /home/user/scoring/scores.json ]; then
    cat /home/user/scoring/scores.json
else
    echo "WARNING: scores.json not found"
    ls -la /home/user/logs/
fi

echo ""
echo "=== Validation ==="
python3 validate.py --compare
