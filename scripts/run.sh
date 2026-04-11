#!/bin/bash
# GPU evaluation: KEYDIFF core claim verification on LongBench.
#
# Core claim: KEYDIFF at 8K budget achieves within 0.04% of Full KV baseline.
# Secondary: KEYDIFF outperforms Sink at both 8K and 6K budgets.
#
# Setting: Qwen2.5-1.5B-Instruct, B=128, 128 tokens generation
# Tasks: 5 representative LongBench tasks, 10 examples each

set -e

cd /home/user

export PYTHONPATH="/home/user/lib/python3.10/site-packages:/home/user/.local/lib/python3.10/site-packages:$PYTHONPATH"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-/dev/shm/hf_datasets}"
export HF_HOME="${HF_HOME:-/dev/shm/hf_home}"

MODEL="/home/user/shared/models/Qwen2.5-1.5B-Instruct"
BLOCK_SIZE=128
MAX_EXAMPLES=10
MAX_NEW_TOKENS=128
DATA_DIR="/home/user/data/longbench_raw/data"

# 5 representative tasks covering different task types
TASKS="narrativeqa,hotpotqa,gov_report,trec,passage_retrieval_en"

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

# ======= 8K Budget =======
echo ""
echo "========== 8K Budget =========="

echo "--- KEYDIFF 8K ---"
python3.10 /home/user/method/runner.py \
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

echo "--- Full KV 32K (no eviction) ---"
python3.10 /home/user/method/runner.py \
    --model "$MODEL" \
    --budget 32768 \
    --block_size "$BLOCK_SIZE" \
    --max_examples $MAX_EXAMPLES \
    --max_new_tokens $MAX_NEW_TOKENS \
    --tasks "$TASKS" \
    --data_dir "$DATA_DIR" \
    --output_prefix "full" \
    --eviction "keydiff" \
    2>&1

echo "--- Sink 8K (4 sink tokens) ---"
python3.10 /home/user/method/runner.py \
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
python3.10 /home/user/method/runner.py \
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
python3.10 /home/user/method/runner.py \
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
python3.10 /home/user/eval/update_scores.py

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