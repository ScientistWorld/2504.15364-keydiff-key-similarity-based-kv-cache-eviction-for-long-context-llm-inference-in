#!/bin/bash
# GPU evaluation: KEYDIFF core claim verification on LongBench.
#
# Core claim: KEYDIFF at 8K budget achieves within 0.04% of Full KV baseline.
# Secondary: KEYDIFF outperforms Sink at both 8K and 6K budgets.
#
# Setting: Qwen2.5-1.5B-Instruct, B=128, 128 tokens generation
# Tasks: 13 LongBench English tasks, 20 examples each
#
# Deviation from paper: Uses Qwen2.5-1.5B-Instruct instead of Llama3.2-3B-Instruct.

set -e

cd /home/user

# CRITICAL: Set PYTHONPATH for Python 3.12 packages (in overlay)
export PYTHONPATH="/home/user/lib/python3.12/site-packages:/home/user/.local/lib/python3.12/site-packages:$PYTHONPATH"

# Debug: print Python environment
echo "=== PYTHON ENVIRONMENT ==="
which python3.12
python3.12 --version
echo "PYTHONPATH=$PYTHONPATH"
python3.12 -c "
import sys, os
sys.path.insert(0, '/home/user/lib/python3.12/site-packages')
sys.path.insert(0, '/home/user/.local/lib/python3.12/site-packages')
print('sys.path:')
for p in sys.path:
    print(' ', p)
print()
# Check if sympy dir exists
sympy_dir = '/home/user/lib/python3.12/site-packages/sympy'
if os.path.isdir(sympy_dir):
    files = os.listdir(sympy_dir)
    print(f'sympy dir: {len(files)} files')
    init_file = os.path.join(sympy_dir, '__init__.py')
    if os.path.exists(init_file):
        print(f'  __init__.py: {os.path.getsize(init_file)} bytes')
    else:
        print(f'  __init__.py: MISSING')
else:
    print(f'sympy dir: NOT FOUND')
try:
    import sympy
    print('sympy import OK:', sympy.__version__)
except ImportError as e:
    print('sympy import FAILED:', e)
try:
    import transformers
    print('transformers OK:', transformers.__version__)
except ImportError as e:
    print('transformers FAILED:', e)
try:
    import torch
    print('torch OK:', torch.__version__)
    print('CUDA:', torch.cuda.is_available())
except ImportError as e:
    print('torch FAILED:', e)
"

export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-/dev/shm/hf_datasets}"
export HF_HOME="${HF_HOME:-/dev/shm/hf_home}"

MODEL="/home/user/shared/models/Qwen2.5-1.5B-Instruct"
BLOCK_SIZE=128
MAX_EXAMPLES=20
MAX_NEW_TOKENS=128
DATA_DIR="/home/user/data/longbench_raw/data"

# 13 English LongBench tasks covering different task types
TASKS="narrativeqa,qasper,multifieldqa_en,hotpotqa,2wikimqa,musique,gov_report,qmsum,trec,triviaqa,samsum,passage_count,passage_retrieval_en"

mkdir -p /home/user/logs /home/user/scoring

echo "=========================================="
echo "KEYDIFF Core Claim Evaluation"
echo "=========================================="
echo "Model: $MODEL"
echo "Block size: $BLOCK_SIZE"
echo "Tasks: $TASKS"
echo "Max examples per task: $MAX_EXAMPLES"
echo "Max new tokens: $MAX_NEW_TOKENS"
echo "=========================================="

# Verify data
if [ ! -d "$DATA_DIR" ]; then
    echo "ERROR: LongBench data not found at $DATA_DIR"
    exit 1
fi
echo "Data: $(ls $DATA_DIR/*.jsonl | wc -l) task files"

# ======= Full KV (no eviction) =======
echo ""
echo "========== Full KV (no eviction) =========="
python3.12 /home/user/method/runner.py \
    --model "$MODEL" \
    --budget 32768 \
    --block_size "$BLOCK_SIZE" \
    --max_examples $MAX_EXAMPLES \
    --max_new_tokens $MAX_NEW_TOKENS \
    --tasks "$TASKS" \
    --data_dir "$DATA_DIR" \
    --output_prefix "full" \
    --eviction "keydiff" \
    --no_eviction \
    2>&1

# ======= 8K Budget =======
echo ""
echo "========== 8K Budget =========="

echo "--- KEYDIFF 8K ---"
python3.12 /home/user/method/runner.py \
    --model "$MODEL" \
    --budget 8192 \
    --block_size "$BLOCK_SIZE" \
    --max_examples $MAX_EXAMPLES \
    --max_new_tokens $MAX_NEW_TOKENS \
    --tasks "$TASKS" \
    --data_dir "$DATA_DIR" \
    --output_prefix "keydiff" \
    --eviction "keydiff" \
    2>&1

echo "--- Sink 8K (4 sink tokens) ---"
python3.12 /home/user/method/runner.py \
    --model "$MODEL" \
    --budget 8192 \
    --block_size "$BLOCK_SIZE" \
    --max_examples $MAX_EXAMPLES \
    --max_new_tokens $MAX_NEW_TOKENS \
    --tasks "$TASKS" \
    --data_dir "$DATA_DIR" \
    --output_prefix "sink" \
    --eviction "sink" \
    --sink_tokens 4 \
    2>&1

# ======= 6K Budget =======
echo ""
echo "========== 6K Budget =========="

echo "--- KEYDIFF 6K ---"
python3.12 /home/user/method/runner.py \
    --model "$MODEL" \
    --budget 6144 \
    --block_size "$BLOCK_SIZE" \
    --max_examples $MAX_EXAMPLES \
    --max_new_tokens $MAX_NEW_TOKENS \
    --tasks "$TASKS" \
    --data_dir "$DATA_DIR" \
    --output_prefix "keydiff_6k" \
    --eviction "keydiff" \
    2>&1

echo "--- Sink 6K (4 sink tokens) ---"
python3.12 /home/user/method/runner.py \
    --model "$MODEL" \
    --budget 6144 \
    --block_size "$BLOCK_SIZE" \
    --max_examples $MAX_EXAMPLES \
    --max_new_tokens $MAX_NEW_TOKENS \
    --tasks "$TASKS" \
    --data_dir "$DATA_DIR" \
    --output_prefix "sink_6k" \
    --eviction "sink" \
    --sink_tokens 4 \
    2>&1

# ======= Compute Scores =======
echo ""
echo "========== Computing Scores =========="
python3.12 /home/user/eval/update_scores.py

echo ""
echo "========== Result files ======"
ls -la /home/user/logs/task_*.json 2>/dev/null || echo "No task result files"

echo ""
echo "========== Scores =========="
if [ -f /home/user/scoring/scores.json ]; then
    cat /home/user/scoring/scores.json
else
    echo "WARNING: scores.json not found"
fi

echo ""
echo "GPU evaluation complete!"
