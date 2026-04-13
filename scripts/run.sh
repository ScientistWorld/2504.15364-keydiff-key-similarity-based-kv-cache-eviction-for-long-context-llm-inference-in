#!/bin/bash
# GPU evaluation with a smoke stage followed by a focused core-claim run.
# Uses official LongBench prompts/lengths, chat templating, and corrected
# block-wise cache handling.

set -e

cd /home/user
export PYTHONPATH="/home/user/lib/python3.12/site-packages:${PYTHONPATH}"
export HF_HOME="${HF_HOME:-/dev/shm/hf_home}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-/dev/shm/hf_datasets}"
export CUDA_MODULE_LOADING=LAZY

MODEL="/home/user/shared/models/Qwen2.5-1.5B-Instruct"
BLOCK_SIZE=128
MAX_EXAMPLES=3
MAX_NEW_TOKENS=512
DATA_DIR="/home/user/data/longbench_raw/data"
TASKS="narrativeqa,hotpotqa,musique,qmsum,passage_count,passage_retrieval_en"
SMOKE_TASKS="narrativeqa,hotpotqa"
SMOKE_EXAMPLES=1

mkdir -p /home/user/logs /home/user/scoring
rm -f /home/user/logs/task_full_*_results.json \
      /home/user/logs/task_keydiff_*_results.json \
      /home/user/logs/task_keydiff_6k_*_results.json \
      /home/user/logs/task_keydiff_norm_*_results.json \
      /home/user/logs/task_keydiff_sw_*_results.json \
      /home/user/logs/task_sink_*_results.json \
      /home/user/logs/full_scores.json \
      /home/user/logs/keydiff_scores.json \
      /home/user/logs/keydiff_6k_scores.json \
      /home/user/logs/keydiff_norm_scores.json \
      /home/user/logs/keydiff_sw_scores.json \
      /home/user/logs/sink_scores.json

echo "=========================================="
echo "KEYDIFF Smoke + Main Evaluation"
echo "=========================================="
echo "Model: $MODEL"
echo "Block size: $BLOCK_SIZE"
echo "Tasks: $TASKS"
echo "Max examples per task: $MAX_EXAMPLES"
echo "Max new tokens cap: $MAX_NEW_TOKENS"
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
    --max_new_tokens 32 \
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
echo "========== KEYDIFF 8K Budget (raw anchor, per-head selection) =========="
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
    --keydiff_anchor_mode "raw"

# ======= KEYDIFF 8K Normalized-Anchor Variant =======
echo ""
echo "========== KEYDIFF 8K Variant (normalized anchor) =========="
python3.12 /home/user/method/runner.py \
    --model "$MODEL" \
    --budget 8192 \
    --block_size "$BLOCK_SIZE" \
    --max_examples $MAX_EXAMPLES \
    --max_new_tokens $MAX_NEW_TOKENS \
    --tasks "$TASKS" \
    --data_dir "$DATA_DIR" \
    --output_prefix "keydiff_norm" \
    --eviction "keydiff" \
    --keydiff_anchor_mode "normalized"

# ======= KEYDIFF 8K Sliding-Window Variant =======
echo ""
echo "========== KEYDIFF 8K Variant (12.5% sliding window) =========="
python3.12 /home/user/method/runner.py \
    --model "$MODEL" \
    --budget 8192 \
    --block_size "$BLOCK_SIZE" \
    --max_examples $MAX_EXAMPLES \
    --max_new_tokens $MAX_NEW_TOKENS \
    --tasks "$TASKS" \
    --data_dir "$DATA_DIR" \
    --output_prefix "keydiff_sw" \
    --eviction "keydiff" \
    --keydiff_anchor_mode "raw" \
    --recent_window_pct 0.125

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
