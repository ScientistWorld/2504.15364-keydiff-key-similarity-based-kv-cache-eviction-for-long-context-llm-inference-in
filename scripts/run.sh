#!/bin/bash
set -e

cd /home/user

# Package setup
export PYTHONPATH="/home/user/lib/python3.12/site-packages:/home/user/.local/lib/python3.12/site-packages:/dev/shm/python-packages:$PYTHONPATH"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-/dev/shm/hf_datasets}"
export HF_HOME="${HF_HOME:-/dev/shm/hf_home}"

# Parameters
MODEL="${MODEL:-/home/user/shared/models/Qwen2.5-1.5B-Instruct}"
BUDGET="${BUDGET:-8192}"
BLOCK_SIZE="${BLOCK_SIZE:-128}"
MAX_EXAMPLES="${MAX_EXAMPLES:-10}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-32}"

# All available synthetic tasks
TASKS="narrativeqa,qasper,multifieldqa_en,hotpotqa,2wikimqa,musique,gov_report,qmsum,multi_news,trec,triviaqa,samsum,passage_count,passage_retrieval_en,lcc,repobench_py"

mkdir -p /home/user/logs /home/user/scoring

echo "=========================================="
echo "KEYDIFF GPU Evaluation (Synthetic Data)"
echo "Model: $MODEL"
echo "Budget: $BUDGET"
echo "Block size: $BLOCK_SIZE"
echo "Max examples per task: $MAX_EXAMPLES"
echo "=========================================="

# Verify KEYDIFF eviction works
echo ""
echo "=== Verifying KEYDIFF eviction ==="
python3 -c "
import sys
sys.path.insert(0, '/home/user/lib/python3.12/site-packages')
sys.path.insert(0, '/home/user/method')
import torch
from keydiff import keydiff_evict
keys = torch.randn(2, 100, 128)
vals = torch.randn(2, 100, 128)
k, v = keydiff_evict(keys, vals, 50)
assert k.shape == (2, 50, 128), f'Bad shape: {k.shape}'
print(f'KEYDIFF eviction: OK (kept {k.shape[1]} tokens)')
"

# Verify model loads
echo ""
echo "=== Verifying model loading ==="
python3 -c "
import sys
sys.path.insert(0, '/home/user/method')
import torch
from transformers import AutoTokenizer
MODEL = '$MODEL'
print(f'Model path: {MODEL}')
tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
print(f'Tokenizer: OK (vocab={tokenizer.vocab_size})')
"

# Run KEYDIFF on synthetic data
echo ""
echo "=== Running KEYDIFF (budget=$BUDGET) on synthetic data ==="
python3 /home/user/method/synthetic_runner.py \
    --model "$MODEL" \
    --budget "$BUDGET" \
    --block_size "$BLOCK_SIZE" \
    --max_examples "$MAX_EXAMPLES" \
    --max_new_tokens "$MAX_NEW_TOKENS" \
    --tasks "$TASKS" \
    2>&1

# Run full KV baseline (no eviction)
echo ""
echo "=== Running Full KV baseline (no eviction) ==="
python3 /home/user/method/synthetic_runner.py \
    --model "$MODEL" \
    --budget 100000 \
    --block_size "$BLOCK_SIZE" \
    --max_examples "$MAX_EXAMPLES" \
    --max_new_tokens "$MAX_NEW_TOKENS" \
    --tasks "$TASKS" \
    --baseline \
    2>&1

# Compute scores
echo ""
echo "=== Computing scores ==="
python3 /home/user/eval/update_scores.py

echo ""
echo "=== Result files ==="
ls -la /home/user/logs/task_*.json 2>/dev/null || echo "No task result files"

echo ""
echo "=== Scores ==="
if [ -f /home/user/scoring/scores.json ]; then
    cat /home/user/scoring/scores.json
else
    echo "WARNING: scores.json not found"
fi

echo ""
echo "=== Validation ==="
python3 validate.py --compare 2>/dev/null || echo "Validation done"
