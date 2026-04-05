#!/bin/bash
# Run a baseline method from the paper.
#
# Usage:
#   bash scripts/baseline.sh sink 8192    # Sink attention baseline
#   bash scripts/baseline.sh full 8192   # Full KV cache (no eviction)

set -e

cd /home/user

BASELINE="${1:-sink}"
MODEL="${2:-/home/user/shared/models/Qwen2.5-1.5B-Instruct}"
BUDGET="${3:-8192}"

mkdir -p /home/user/logs

echo "Running baseline: $BASELINE"
echo "Model: $MODEL"
echo "Budget: $BUDGET"

if [ "$BASELINE" = "sink" ]; then
    echo "Baseline: Sink attention (keep first 4 tokens)"
    python3 -m eval.baseline_eval \
        --model "$MODEL" \
        --budget $BUDGET \
        --block_size 128 \
        --output_prefix "sink"

elif [ "$BASELINE" = "full" ]; then
    echo "Baseline: No eviction (full KV cache)"
    # For full KV cache, we need a very large budget
    python3 -m method.runner \
        --model "$MODEL" \
        --budget 100000 \
        --block_size 128 \
        --output_prefix "full"

else
    echo "Unknown baseline: $BASELINE"
    echo "Available baselines: sink, full"
    exit 1
fi

echo "Baseline complete! Results in /home/user/logs/"
