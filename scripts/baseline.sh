#!/bin/bash
# Run baseline evaluations on LongBench.
#
# Runs the Sink attention baseline and Full KV baseline for comparison.
# These are used as reference baselines for KEYDIFF evaluation.

set -e

cd /home/user

MODEL="${MODEL:-/home/user/shared/models/Qwen2.5-1.5B-Instruct}"
BUDGET="${BUDGET:-8192}"
BLOCK_SIZE="${BLOCK_SIZE:-128}"
MAX_EXAMPLES="${MAX_EXAMPLES:-}"
TASKS="${TASKS:-narrativeqa,hotpotqa,musique,gov_report,qmsum,trec,triviaqa,samsum,passage_count,passage_retrieval_en}"

mkdir -p /home/user/logs

echo "=========================================="
echo "Baseline Evaluation on LongBench"
echo "=========================================="
echo "Model: $MODEL"
echo "Budget: $BUDGET"
echo "Block size: $BLOCK_SIZE"
echo "Tasks: $TASKS"
echo "=========================================="

# Sink baseline
echo ""
echo "=== Sink Attention Baseline (8K) ==="
python3.10 /home/user/method/runner.py \
    --model "$MODEL" \
    --budget 8192 \
    --block_size "$BLOCK_SIZE" \
    --eviction "sink" \
    --sink_tokens 4 \
    --output_prefix "sink" \
    --tasks "$TASKS" \
    --data_dir "/home/user/data/longbench_raw/data" \
    ${MAX_EXAMPLES:+--max_examples $MAX_EXAMPLES}

echo ""
echo "Baseline evaluation complete!"
echo "Run 'bash scripts/evaluate.sh' to compute scores."