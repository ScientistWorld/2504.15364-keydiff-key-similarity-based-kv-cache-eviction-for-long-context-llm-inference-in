#!/bin/bash
# Run KEYDIFF evaluation on LongBench.
#
# Usage:
#   bash scripts/method.sh                    # default: 8K budget, 7 tasks
#   bash scripts/method.sh --budget 6144     # 6K budget
#   bash scripts/method.sh --max_examples 10 # run 10 examples per task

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
KEYDIFF_SHARED_TOKEN_INDICES="${KEYDIFF_SHARED_TOKEN_INDICES:-0}"

mkdir -p /home/user/logs /home/user/scoring

echo "=========================================="
echo "KEYDIFF Evaluation on LongBench"
echo "=========================================="
echo "Model: $MODEL"
echo "Budget: $BUDGET"
echo "Block size: $BLOCK_SIZE"
echo "Max examples per task: $MAX_EXAMPLES"
echo "Max new tokens cap: $MAX_NEW_TOKENS"
echo "Tasks: $TASKS"
echo "=========================================="

OUTPUT_PREFIX="keydiff"
if [ "$BUDGET" = "6144" ]; then
    OUTPUT_PREFIX="keydiff_6k"
fi

python3.12 /home/user/method/runner.py \
    --model "$MODEL" \
    --budget "$BUDGET" \
    --block_size "$BLOCK_SIZE" \
    --max_examples "$MAX_EXAMPLES" \
    --max_new_tokens "$MAX_NEW_TOKENS" \
    --tasks "$TASKS" \
    --data_dir "$DATA_DIR" \
    --output_prefix "$OUTPUT_PREFIX" \
    --eviction "keydiff" \
    --attn_implementation "sdpa" \
    --keydiff_anchor_mode "raw" \
    $([ "$KEYDIFF_SHARED_TOKEN_INDICES" = "1" ] && echo "--keydiff_shared_token_indices")

echo ""
echo "Calling evaluate.sh..."
bash /home/user/scripts/evaluate.sh
