#!/bin/bash
# Job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace before submitting.

set -e

cd /home/user

# Parameters (override via environment variables)
MODEL="${MODEL:-/home/user/shared/models/Qwen2.5-1.5B-Instruct}"
BUDGET="${BUDGET:-8192}"
BLOCK_SIZE="${BLOCK_SIZE:-128}"
MAX_EXAMPLES="${MAX_EXAMPLES:-2}"

mkdir -p /home/user/logs

echo "=========================================="
echo "KEYDIFF Evaluation Job"
echo "Model: $MODEL"
echo "Budget: $BUDGET"
echo "Block size: $BLOCK_SIZE"
echo "Max examples: ${MAX_EXAMPLES:-all}"
echo "=========================================="

# Run KEYDIFF on LongBench
PYTHON_CMD="python3 -m method.runner"
PYTHON_CMD="$PYTHON_CMD --model $MODEL"
PYTHON_CMD="$PYTHON_CMD --budget $BUDGET"
PYTHON_CMD="$PYTHON_CMD --block_size $BLOCK_SIZE"

if [ -n "$MAX_EXAMPLES" ]; then
    PYTHON_CMD="$PYTHON_CMD --max_examples $MAX_EXAMPLES"
fi

echo "Running: $PYTHON_CMD"
eval $PYTHON_CMD

echo ""
echo "Computing scores..."
python3 -m eval.longbench_eval --load-results "/home/user/logs/task_*_results.json" --output /home/user/scoring/scores.json

echo ""
echo "Results:"
cat /home/user/logs/scores.json
