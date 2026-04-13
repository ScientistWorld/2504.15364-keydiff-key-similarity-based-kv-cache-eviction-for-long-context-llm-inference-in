#!/bin/bash
# GPU evaluation with a smoke stage followed by the main proxy LongBench run.
# Uses the corrected block-wise cache path and official LongBench metrics.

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
SMOKE_TASKS="narrativeqa,hotpotqa"
SMOKE_EXAMPLES=1

mkdir -p /home/user/logs /home/user/scoring
rm -f /home/user/logs/task_full_*_results.json \
      /home/user/logs/task_keydiff_*_results.json \
      /home/user/logs/task_keydiff_6k_*_results.json \
      /home/user/logs/task_sink_*_results.json

echo "=========================================="
echo "KEYDIFF Smoke + Main Evaluation"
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

# ======= Smoke test =======
echo ""
echo "========== Smoke Test: KEYDIFF 8K =========="
python3.12 /home/user/method/runner.py \
    --model "$MODEL" \
    --budget 8192 \
    --block_size "$BLOCK_SIZE" \
    --max_examples $SMOKE_EXAMPLES \
    --max_new_tokens 16 \
    --tasks "$SMOKE_TASKS" \
    --data_dir "$DATA_DIR" \
    --output_prefix "keydiff" \
    --eviction "keydiff"

rm -f /home/user/logs/task_keydiff_*_results.json

# ======= Full KV (block-wise, no eviction) =======
echo ""
echo "========== Full KV (block-wise, no eviction) =========="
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
    --no_eviction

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
    --eviction "keydiff"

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
    --eviction "keydiff"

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
    --sink_tokens 4

# ======= Compute Scores =======
echo ""
echo "========== Computing Scores =========="
bash /home/user/scripts/evaluate.sh

echo ""
echo "GPU evaluation complete!"
