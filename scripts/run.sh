#!/bin/bash
# GPU evaluation: KEYDIFF comprehensive final run.
#
# Evaluates 4 methods on 7 LongBench tasks with 10 ex/task, 64 new tokens.
# Uses Qwen2.5-1.5B-Instruct, B=128.
#
# Core claim: KEYDIFF 8K achieves near Full KV performance.
# Secondary: KEYDIFF outperforms Sink at both 8K and 6K budgets.

set -e

cd /home/user
export PYTHONPATH="/home/user/lib/python3.12/site-packages:${PYTHONPATH}"
export HF_HOME="${HF_HOME:-/dev/shm/hf_home}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-/dev/shm/hf_datasets}"
export CUDA_MODULE_LOADING=LAZY

MODEL="/home/user/shared/models/Qwen2.5-1.5B-Instruct"
BLOCK_SIZE=128
MAX_EXAMPLES=10
MAX_NEW_TOKENS=64
DATA_DIR="/home/user/data/longbench_raw/data"
TASKS="narrativeqa,hotpotqa,gov_report,qmsum,samsum,multi_news,triviaqa"

mkdir -p /home/user/logs /home/user/scoring

echo "=========================================="
echo "KEYDIFF Comprehensive Evaluation"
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

# ======= KEYDIFF 8K Budget =======
echo ""
echo "========== KEYDIFF 8K Budget =========="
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

# ======= KEYDIFF 6K Budget =======
echo ""
echo "========== KEYDIFF 6K Budget =========="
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

# ======= Sink 8K Budget =======
echo ""
echo "========== Sink 8K Budget (4 sink tokens) =========="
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