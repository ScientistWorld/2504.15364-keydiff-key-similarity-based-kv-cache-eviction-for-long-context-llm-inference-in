#!/bin/bash
# End-to-end reproduction of KEYDIFF paper results.
#
# This script reproduces the KEYDIFF method on LongBench from scratch.
# Run this once inside the container after data is downloaded.
#
# Deviation from paper: Uses Qwen2.5-1.5B-Instruct instead of Llama3.2-3B-Instruct.
# The core claim (KEYDIFF near full KV) should hold for any GQA model.
#
# Usage: bash scripts/reproduce.sh

set -e

cd /home/user

export PYTHONPATH="/home/user/lib/python3.12/site-packages:${PYTHONPATH}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-/dev/shm/hf_datasets}"
export HF_HOME="${HF_HOME:-/dev/shm/hf_home}"
export CUDA_MODULE_LOADING=LAZY

if [ -f /home/user/shared/models/Qwen2.5-1.5B-Instruct/config.json ]; then
    MODEL="${MODEL:-/home/user/shared/models/Qwen2.5-1.5B-Instruct}"
else
    MODEL="${MODEL:-/home/user/data/downloads/Qwen2.5-1.5B-Instruct}"
fi

if [ -d /home/user/data/downloads/longbench/data ]; then
    DATA_DIR="${DATA_DIR:-/home/user/data/downloads/longbench/data}"
else
    DATA_DIR="${DATA_DIR:-/home/user/data/longbench_raw/data}"
fi

TASKS="${TASKS:-narrativeqa,qasper,multifieldqa_en,hotpotqa,2wikimqa,musique,gov_report,qmsum,multi_news,trec,triviaqa,samsum,passage_count,passage_retrieval_en,lcc,repobench_py}"
MAX_EXAMPLES="${MAX_EXAMPLES:-8}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-512}"
BLOCK_SIZE="${BLOCK_SIZE:-128}"

mkdir -p /home/user/logs /home/user/scoring
rm -f /home/user/logs/task_full_*_results.json \
      /home/user/logs/task_keydiff_*_results.json \
      /home/user/logs/task_keydiff_6k_*_results.json \
      /home/user/logs/task_keydiff_norm_*_results.json \
      /home/user/logs/task_keydiff_sw_*_results.json \
      /home/user/logs/task_keydiff_abspos_*_results.json \
      /home/user/logs/task_keydiff_per_head_*_results.json \
      /home/user/logs/task_keydiff_shared_sw_*_results.json \
      /home/user/logs/task_sink_*_results.json \
      /home/user/logs/full_scores.json \
      /home/user/logs/keydiff_scores.json \
      /home/user/logs/keydiff_6k_scores.json \
      /home/user/logs/keydiff_norm_scores.json \
      /home/user/logs/keydiff_sw_scores.json \
      /home/user/logs/keydiff_abspos_scores.json \
      /home/user/logs/keydiff_per_head_scores.json \
      /home/user/logs/keydiff_shared_sw_scores.json \
      /home/user/logs/sink_scores.json

echo "=========================================="
echo "KEYDIFF Reproduction - End to End"
echo "=========================================="
echo "Model: $MODEL"
echo "Tasks: $TASKS"
echo "Max examples per task: $MAX_EXAMPLES"
echo "Max new tokens cap: $MAX_NEW_TOKENS"
echo "=========================================="

# Full KV (no eviction) baseline
echo ""
echo "--- Full KV (no eviction) ---"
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
    --attn_implementation "sdpa" \
    --no_eviction

# KEYDIFF 8K budget
echo ""
echo "--- KEYDIFF 8K budget (raw anchor, per-KV-head token positions) ---"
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
    --attn_implementation "sdpa" \
    --keydiff_anchor_mode "raw"

# KEYDIFF 6K budget
echo ""
echo "--- KEYDIFF 6K budget (raw anchor, per-KV-head token positions) ---"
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
    --attn_implementation "sdpa" \
    --keydiff_anchor_mode "raw"

# Sink 8K baseline
echo ""
echo "--- Sink 8K (baseline) ---"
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
    --attn_implementation "sdpa" \
    --sink_tokens 4

# Compute scores
echo ""
echo "--- Computing scores ---"
bash /home/user/scripts/evaluate.sh

echo ""
echo "=========================================="
echo "Reproduction complete!"
echo "=========================================="
echo ""
echo "Results:"
cat /home/user/scoring/scores.json

echo ""
echo "Run: python3.12 validate.py --compare"
echo "to compare against paper reference numbers."
