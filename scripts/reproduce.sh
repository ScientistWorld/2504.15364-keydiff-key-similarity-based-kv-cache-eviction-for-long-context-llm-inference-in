#!/bin/bash
# End-to-end reproduction of KEYDIFF paper results.
#
# This script reproduces the KEYDIFF method on LongBench from scratch.
# Run this once inside the container after data is downloaded.
#
# Deviation from paper: Uses Qwen2.5-1.5B-Instruct instead of Llama3.2-3B-Instruct.
# The core claim (KEYDIFF near full KV) should hold for any GQA model.

set -e

cd /home/user

export PYTHONPATH="/home/user/lib/python3.12/site-packages:/home/user/.local/lib/python3.12/site-packages:$PYTHONPATH"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-/dev/shm/hf_datasets}"
export HF_HOME="${HF_HOME:-/dev/shm/hf_home}"

MODEL="/home/user/shared/models/Qwen2.5-1.5B-Instruct"
DATA_DIR="/home/user/data/longbench_raw/data"
TASKS="narrativeqa,hotpotqa,gov_report,trec,passage_retrieval_en"
MAX_EXAMPLES=10
MAX_NEW_TOKENS=128
BLOCK_SIZE=128

mkdir -p /home/user/logs /home/user/scoring

echo "=========================================="
echo "KEYDIFF Reproduction - End to End"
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
    --no_eviction

# KEYDIFF 8K budget
echo ""
echo "--- KEYDIFF 8K budget ---"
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

# KEYDIFF 6K budget
echo ""
echo "--- KEYDIFF 6K budget ---"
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
    --sink_tokens 4

# Compute scores
echo ""
echo "--- Computing scores ---"
python3.12 /home/user/eval/update_scores.py

echo ""
echo "=========================================="
echo "Reproduction complete!"
echo "=========================================="
echo ""
echo "Results:"
cat /home/user/scoring/scores.json
