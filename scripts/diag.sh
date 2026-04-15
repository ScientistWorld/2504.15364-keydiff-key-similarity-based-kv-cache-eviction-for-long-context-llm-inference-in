#!/bin/bash
# Minimal diagnostic: test KEYDIFF block-wise generation with tiny inputs.
# Goal: isolate whether the block-wise loop produces ANY output.
#
# Test 1: Small prompt (100 tokens) + 10 new tokens
# Test 2: Medium prompt (1K tokens) + 10 new tokens
# Test 3: Longer prompt (4K tokens) + 10 new tokens
#
# If ALL produce empty output = bug in generation loop.
# If only 4K produces empty = memory issue.

set -e
cd /home/user
export PYTHONPATH="/home/user/lib/python3.12/site-packages:${PYTHONPATH}"
export HF_HOME="${HF_HOME:-/dev/shm/hf_home}"

MODEL="/home/user/data/downloads/Qwen2.5-1.5B-Instruct"
BLOCK_SIZE=128

mkdir -p /home/user/logs

echo "=== PYTHON ENVIRONMENT ==="
python3.12 -c "import torch; import transformers; import sympy; print('All imports OK')"
echo ""

echo "=== TEST 1: Small prompt (100 tokens, 10 new tokens) ==="
python3.12 /home/user/method/runner.py \
    --model "$MODEL" \
    --budget 8192 \
    --block_size $BLOCK_SIZE \
    --max_examples 1 \
    --max_new_tokens 10 \
    --tasks "narrativeqa" \
    --data_dir "/home/user/data/downloads/longbench/data" \
    --output_prefix "diag_small" \
    --eviction "keydiff" \
    2>&1

echo ""
echo "=== TEST 2: Medium prompt (2048 tokens, 10 new tokens) ==="
python3.12 /home/user/method/runner.py \
    --model "$MODEL" \
    --budget 8192 \
    --block_size $BLOCK_SIZE \
    --max_examples 1 \
    --max_new_tokens 10 \
    --tasks "narrativeqa" \
    --data_dir "/home/user/data/downloads/longbench/data" \
    --output_prefix "diag_med" \
    --eviction "keydiff" \
    --input_length 2048 \
    2>&1

echo ""
echo "=== TEST 3: Longer prompt (4096 tokens, 10 new tokens) ==="
python3.12 /home/user/method/runner.py \
    --model "$MODEL" \
    --budget 8192 \
    --block_size $BLOCK_SIZE \
    --max_examples 1 \
    --max_new_tokens 10 \
    --tasks "narrativeqa" \
    --data_dir "/home/user/data/downloads/longbench/data" \
    --output_prefix "diag_long" \
    --eviction "keydiff" \
    --input_length 4096 \
    2>&1

echo ""
echo "=== DIAGNOSTIC RESULTS ==="
for prefix in diag_small diag_med diag_long; do
    f="/home/user/logs/task_${prefix}_narrativeqa_results.json"
    if [ -f "$f" ]; then
        python3.12 -c "
import json
with open('$f') as fp:
    d = json.load(fp)
for r in d:
    print(f'  $prefix: pred=\"{r[\"prediction\"]}\" len={len(r[\"prediction\"])} score={r[\"score\"]:.4f}')
"
    else
        echo "  $prefix: FILE NOT FOUND"
    fi
done
