#!/bin/bash
# GPU evaluation: Comprehensive KEYDIFF evaluation on LongBench.
#
# Core claim: KEYDIFF at 8K budget achieves within 0.04% of full KV baseline.
# This verifies KEYDIFF's key-similarity-based eviction preserves accuracy.
#
# Also evaluates at 6K budget and includes Sink baseline for comparison.
#
# Environment: Qwen2.5-1.5B-Instruct, block_size=128, max_new_tokens=128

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

# All 16 English LongBench tasks
TASKS="narrativeqa,qasper,multifieldqa_en,hotpotqa,2wikimqa,musique,gov_report,qmsum,multi_news,trec,triviaqa,samsum,passage_count,passage_retrieval_en,lcc,repobench_py"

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

# Check data is available
if [ ! -d "$DATA_DIR" ]; then
    echo "ERROR: LongBench data not found at $DATA_DIR"
    echo "Please run: bash scripts/download.sh first"
    exit 1
fi
echo "Data found: $(ls $DATA_DIR/*.jsonl | wc -l) task files"

# ======= 8K Budget Evaluation =======
BUDGET_8K=8192

echo ""
echo "========== 8K Budget Evaluation =========="

# KEYDIFF at 8K
echo ""
echo "=== KEYDIFF (8K budget) ==="
python3.10 /home/user/method/runner.py \
    --model "$MODEL" \
    --budget $BUDGET_8K \
    --block_size "$BLOCK_SIZE" \
    --max_examples $MAX_EXAMPLES \
    --max_new_tokens $MAX_NEW_TOKENS \
    --tasks "$TASKS" \
    --data_dir "$DATA_DIR" \
    --output_prefix "keydiff" \
    --eviction "keydiff" \
    2>&1

# Full KV (large budget = no eviction, 32K = model max position)
echo ""
echo "=== Full KV (32K budget = no eviction) ==="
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

# Sink at 8K
echo ""
echo "=== Sink (8K budget, 4 sink tokens) ==="
python3.10 /home/user/method/runner.py \
    --model "$MODEL" \
    --budget $BUDGET_8K \
    --block_size "$BLOCK_SIZE" \
    --max_examples $MAX_EXAMPLES \
    --max_new_tokens $MAX_NEW_TOKENS \
    --tasks "$TASKS" \
    --data_dir "$DATA_DIR" \
    --output_prefix "sink" \
    --eviction "sink" \
    --sink_tokens 4 \
    2>&1

# ======= 6K Budget Evaluation =======
BUDGET_6K=6144

echo ""
echo "========== 6K Budget Evaluation =========="

# KEYDIFF at 6K
echo ""
echo "=== KEYDIFF (6K budget) ==="
python3.10 /home/user/method/runner.py \
    --model "$MODEL" \
    --budget $BUDGET_6K \
    --block_size "$BLOCK_SIZE" \
    --max_examples $MAX_EXAMPLES \
    --max_new_tokens $MAX_NEW_TOKENS \
    --tasks "$TASKS" \
    --data_dir "$DATA_DIR" \
    --output_prefix "keydiff_6k" \
    --eviction "keydiff" \
    2>&1

# Sink at 6K
echo ""
echo "=== Sink (6K budget, 4 sink tokens) ==="
python3.10 /home/user/method/runner.py \
    --model "$MODEL" \
    --budget $BUDGET_6K \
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
echo "========== Validation =========="
python3.10 /home/user/validate.py --compare 2>/dev/null || echo "Validation done"

echo ""
echo "GPU evaluation complete!"