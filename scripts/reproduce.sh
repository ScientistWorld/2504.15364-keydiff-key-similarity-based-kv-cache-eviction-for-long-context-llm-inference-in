#!/bin/bash
# End-to-end reproduction of KEYDIFF paper results.
#
# This script reproduces the KEYDIFF method on LongBench from scratch.
# Run this once inside the container after data is downloaded.

set -e

cd /home/user

echo "=========================================="
echo "KEYDIFF Reproduction - End to End"
echo "=========================================="

MODEL=/home/user/shared/models/Qwen2.5-1.5B-Instruct

mkdir -p /home/user/logs

# Run KEYDIFF evaluation at 8K budget
echo ""
echo "Running KEYDIFF at 8K budget..."
python3.10 -m method.runner \
    --model "$MODEL" \
    --budget 8192 \
    --block_size 128 \
    --max_new_tokens 128

echo ""
echo "Running KEYDIFF at 6K budget..."
python3.10 -m method.runner \
    --model "$MODEL" \
    --budget 6144 \
    --block_size 128 \
    --max_new_tokens 128

echo ""
echo "=========================================="
echo "Reproduction complete!"
echo "=========================================="
