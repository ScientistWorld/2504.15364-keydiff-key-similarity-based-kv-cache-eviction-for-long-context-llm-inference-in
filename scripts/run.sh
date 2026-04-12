#!/bin/bash
# GPU evaluation: KEYDIFF core claim verification on LongBench.
#
# Core claim: KEYDIFF at 8K budget achieves within 0.04% of Full KV baseline.
# Secondary: KEYDIFF outperforms Sink at both 8K and 6K budgets.
#
# Fixed: generate_blockwise now passes full all_input_ids each step.
# Fixed: max_input=8192 to prevent OOM on single GPU.
# Fixed: Full KV uses 32K budget (eviction never triggers on 8K inputs).
#
# Setting: Qwen2.5-1.5B-Instruct, B=128, 64 new tokens
# Tasks: 3 tasks (representative), 5 examples each

set -e

cd /home/user
export PYTHONPATH="/home/user/lib/python3.12/site-packages:${PYTHONPATH}"
export HF_HOME="${HF_HOME:-/dev/shm/hf_home}"
export CUDA_MODULE_LOADING=LAZY

MODEL="/home/user/shared/models/Qwen2.5-1.5B-Instruct"
BLOCK_SIZE=128
MAX_EXAMPLES=5
MAX_NEW_TOKENS=64
DATA_DIR="/home/user/data/longbench_raw/data"

# 3 representative LongBench tasks (QA, summarization, retrieval)
TASKS="narrativeqa,hotpotqa,samsum"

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

# ======= Full KV (32K budget = no eviction for our 8K inputs) =======
echo ""
echo "========== Full KV (budget=32K) =========="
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
    --large_budget \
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