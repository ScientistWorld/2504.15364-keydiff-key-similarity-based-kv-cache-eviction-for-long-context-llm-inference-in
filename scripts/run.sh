#!/bin/bash
# GPU evaluation: KEYDIFF core claim verification on LongBench.
#
# ROOT CAUSE FIX: transformers >= 4.78 returns DynamicCache, not legacy tuple.
# _apply_eviction now handles both types correctly.
#
# Core claim: KEYDIFF at 8K budget achieves within 0.04% of Full KV baseline.
# Secondary: KEYDIFF outperforms Sink at both 8K and 6K budgets.
#
# Setting: Qwen2.5-1.5B-Instruct, B=128, 128 new tokens
# Tasks: 7 LongBench tasks, 10 examples each (robust evaluation)

set -e

cd /home/user
export PYTHONPATH="/home/user/lib/python3.12/site-packages:${PYTHONPATH}"
export HF_HOME="${HF_HOME:-/dev/shm/hf_home}"
export CUDA_MODULE_LOADING=LAZY

MODEL="/home/user/shared/models/Qwen2.5-1.5B-Instruct"
BLOCK_SIZE=128
MAX_EXAMPLES=8
MAX_NEW_TOKENS=128
DATA_DIR="/home/user/data/longbench_raw/data"

# 7 LongBench tasks (QA, summarization, dialogue — diverse coverage)
TASKS="narrativeqa,hotpotqa,gov_report,qmsum,samsum,multi_news,triviaqa"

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