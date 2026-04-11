#!/bin/bash
# Run KEYDIFF evaluation on LongBench.
#
# Usage:
#   bash scripts/method.sh                    # default: 8K budget, all tasks
#   bash scripts/method.sh --budget 6144     # 6K budget
#   bash scripts/method.sh --max_examples 5  # quick test

set -e

cd /home/user

# Default parameters
MODEL="${MODEL:-/home/user/shared/models/Qwen2.5-1.5B-Instruct}"
BUDGET="${BUDGET:-8192}"
BLOCK_SIZE="${BLOCK_SIZE:-128}"
MAX_EXAMPLES="${MAX_EXAMPLES:-}"
RECENT_WINDOW_PCT="${RECENT_WINDOW_PCT:-0.0}"

mkdir -p /home/user/logs

echo "=========================================="
echo "KEYDIFF Evaluation on LongBench"
echo "=========================================="
echo "Model: $MODEL"
echo "Budget: $BUDGET"
echo "Block size: $BLOCK_SIZE"
echo "Max examples: ${MAX_EXAMPLES:-all}"
echo "Recent window: ${RECENT_WINDOW_PCT}"
echo "=========================================="

# Build command
PYTHON_CMD="python3.10 -m method.runner"
PYTHON_CMD="$PYTHON_CMD --model $MODEL"
PYTHON_CMD="$PYTHON_CMD --budget $BUDGET"
PYTHON_CMD="$PYTHON_CMD --block_size $BLOCK_SIZE"

if [ -n "$MAX_EXAMPLES" ]; then
    PYTHON_CMD="$PYTHON_CMD --max_examples $MAX_EXAMPLES"
fi

if [ "$RECENT_WINDOW_PCT" != "0.0" ]; then
    PYTHON_CMD="$PYTHON_CMD --recent_window_pct $RECENT_WINDOW_PCT"
fi

echo "Running: $PYTHON_CMD"
eval $PYTHON_CMD

echo ""
echo "Calling evaluate.sh..."
bash scripts/evaluate.sh
