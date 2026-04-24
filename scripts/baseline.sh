#!/bin/bash
# Run baseline evaluations on LongBench.
#
# Runs the Sink attention baseline and Full KV baseline for comparison.
# These are used as reference baselines for KEYDIFF evaluation.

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
BUDGET="${BUDGET:-8192}"
BLOCK_SIZE="${BLOCK_SIZE:-128}"
MAX_EXAMPLES="${MAX_EXAMPLES:-5}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-512}"
TASKS="${TASKS:-narrativeqa,hotpotqa,gov_report,qmsum,samsum,multi_news,triviaqa}"
if [ -d /home/user/data/downloads/longbench/data ]; then
    DATA_DIR="${DATA_DIR:-/home/user/data/downloads/longbench/data}"
else
    DATA_DIR="${DATA_DIR:-/home/user/data/longbench_raw/data}"
fi

mkdir -p /home/user/logs /home/user/scoring

echo "=========================================="
echo "Baseline Evaluation on LongBench"
echo "=========================================="
echo "Model: $MODEL"
echo "Budget: $BUDGET"
echo "Block size: $BLOCK_SIZE"
echo "Max examples per task: $MAX_EXAMPLES"
echo "Tasks: $TASKS"
echo "=========================================="

# Full KV baseline (32K budget = no eviction for our 8K inputs)
echo ""
echo "=== Full KV (no eviction) ==="
python3.12 /home/user/method/runner.py \
    --model "$MODEL" \
    --budget 32768 \
    --block_size "$BLOCK_SIZE" \
    --max_examples "$MAX_EXAMPLES" \
    --max_new_tokens "$MAX_NEW_TOKENS" \
    --eviction "keydiff" \
    --output_prefix "full" \
    --attn_implementation "sdpa" \
    --no_eviction \
    --tasks "$TASKS" \
    --data_dir "$DATA_DIR"

# Sink baseline
echo ""
echo "=== Sink Attention Baseline ==="
python3.12 /home/user/method/runner.py \
    --model "$MODEL" \
    --budget "$BUDGET" \
    --block_size "$BLOCK_SIZE" \
    --max_examples "$MAX_EXAMPLES" \
    --max_new_tokens "$MAX_NEW_TOKENS" \
    --eviction "sink" \
    --attn_implementation "sdpa" \
    --sink_tokens 4 \
    --output_prefix "sink" \
    --tasks "$TASKS" \
    --data_dir "$DATA_DIR"

echo ""
echo "Baseline evaluation complete!"
echo "Run 'bash scripts/evaluate.sh' to compute scores."
