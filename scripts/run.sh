#!/bin/bash
# GPU evaluation with a smoke stage followed by a focused core-claim diagnostic run.
# Uses official LongBench prompts/lengths, chat templating, and corrected
# block-wise cache handling.

set -e

cd /home/user
export PYTHONPATH="/home/user/lib/python3.12/site-packages:${PYTHONPATH}"
export HF_HOME="${HF_HOME:-/dev/shm/hf_home}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-/dev/shm/hf_datasets}"
export CUDA_MODULE_LOADING=LAZY

MODEL="/home/user/data/downloads/Qwen2.5-1.5B-Instruct"
BLOCK_SIZE=128
ATTN_IMPL="sdpa"
MAX_EXAMPLES=3
MAX_NEW_TOKENS=512
DATA_DIR="/home/user/data/longbench_raw/data"
TASKS="narrativeqa,hotpotqa,qmsum,passage_retrieval_en"
SMOKE_TASKS="narrativeqa,hotpotqa"
SMOKE_EXAMPLES=1

mkdir -p /home/user/logs /home/user/scoring
rm -f /home/user/logs/task_full_*_results.json \
      /home/user/logs/task_keydiff_*_results.json \
      /home/user/logs/task_keydiff_6k_*_results.json \
      /home/user/logs/task_keydiff_sw_*_results.json \
      /home/user/logs/task_keydiff_abspos_*_results.json \
      /home/user/logs/task_keydiff_per_head_*_results.json \
      /home/user/logs/task_keydiff_shared_sw_*_results.json \
      /home/user/logs/task_sink_*_results.json \
      /home/user/logs/full_scores.json \
      /home/user/logs/keydiff_scores.json \
      /home/user/logs/keydiff_6k_scores.json \
      /home/user/logs/keydiff_sw_scores.json \
      /home/user/logs/keydiff_abspos_scores.json \
      /home/user/logs/keydiff_per_head_scores.json \
      /home/user/logs/keydiff_shared_sw_scores.json \
      /home/user/logs/sink_scores.json

echo "=========================================="
echo "KEYDIFF Smoke + Main Evaluation"
echo "=========================================="
echo "Model: $MODEL"
echo "Block size: $BLOCK_SIZE"
echo "Attention implementation: $ATTN_IMPL"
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
echo "========== Smoke Test: KEYDIFF 8K (shared token positions) =========="
python3.12 /home/user/method/runner.py \
    --model "$MODEL" \
    --budget 8192 \
    --block_size "$BLOCK_SIZE" \
    --max_examples $SMOKE_EXAMPLES \
    --max_new_tokens 32 \
    --tasks "$SMOKE_TASKS" \
    --data_dir "$DATA_DIR" \
    --output_prefix "keydiff" \
    --eviction "keydiff" \
    --keydiff_anchor_mode "raw" \
    --attn_implementation "$ATTN_IMPL" \
    --keydiff_shared_token_indices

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
    --attn_implementation "$ATTN_IMPL" \
    --no_eviction

# ======= KEYDIFF 8K Budget =======
echo ""
echo "========== KEYDIFF 8K Budget (raw anchor, per-KV-head token positions) =========="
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
    --keydiff_anchor_mode "raw" \
    --attn_implementation "$ATTN_IMPL"

# ======= KEYDIFF 8K Absolute cache_position diagnostic =======
echo ""
echo "========== KEYDIFF 8K Budget (absolute cache_position diagnostic) =========="
python3.12 /home/user/method/runner.py \
    --model "$MODEL" \
    --budget 8192 \
    --block_size "$BLOCK_SIZE" \
    --max_examples $MAX_EXAMPLES \
    --max_new_tokens $MAX_NEW_TOKENS \
    --tasks "$TASKS" \
    --data_dir "$DATA_DIR" \
    --output_prefix "keydiff_abspos" \
    --eviction "keydiff" \
    --attn_implementation "$ATTN_IMPL" \
    --keydiff_anchor_mode "raw" \
    --cache_position_mode "absolute"

# ======= KEYDIFF 8K with sliding window =======
echo ""
echo "========== KEYDIFF 8K Budget + Sliding Window (25% recent reserve, shared positions) =========="
python3.12 /home/user/method/runner.py \
    --model "$MODEL" \
    --budget 8192 \
    --block_size "$BLOCK_SIZE" \
    --max_examples $MAX_EXAMPLES \
    --max_new_tokens $MAX_NEW_TOKENS \
    --tasks "$TASKS" \
    --data_dir "$DATA_DIR" \
    --output_prefix "keydiff_shared_sw" \
    --eviction "keydiff" \
    --keydiff_anchor_mode "raw" \
    --attn_implementation "$ATTN_IMPL" \
    --keydiff_shared_token_indices \
    --recent_window_pct 0.25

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
    --attn_implementation "$ATTN_IMPL" \
    --sink_tokens 4

# ======= Compute Scores =======
echo ""
echo "========== Computing Scores =========="
bash /home/user/scripts/evaluate.sh

echo ""
echo "GPU evaluation complete!"
