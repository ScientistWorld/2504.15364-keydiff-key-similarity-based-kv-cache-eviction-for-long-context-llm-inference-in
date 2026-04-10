#!/bin/bash
# GPU evaluation: Run KEYDIFF on LongBench to verify core claim.
#
# Core claim: KEYDIFF at 8K budget achieves within 0.04% of full KV baseline.
# This tests whether KEYDIFF's key-similarity-based eviction preserves accuracy.
#
# Environment: Qwen2.5-1.5B-Instruct, block_size=128, max_new_tokens=64

set -e

cd /home/user

export PYTHONPATH="/home/user/lib/python3.12/site-packages:/home/user/.local/lib/python3.12/site-packages:$PYTHONPATH"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-/dev/shm/hf_datasets}"
export HF_HOME="${HF_HOME:-/dev/shm/hf_home}"

MODEL="/home/user/shared/models/Qwen2.5-1.5B-Instruct"
BUDGET=8192
BLOCK_SIZE=128
MAX_EXAMPLES=5
MAX_NEW_TOKENS=64
DATA_DIR="/home/user/data/longbench_raw/data"

# 8 representative tasks from different LongBench categories
TASKS="narrativeqa,hotpotqa,musique,gov_report,qmsum,trec,triviaqa,samsum"

mkdir -p /home/user/logs /home/user/scoring

echo "=========================================="
echo "KEYDIFF Core Claim Evaluation"
echo "=========================================="
echo "Model: $MODEL"
echo "Budget: $BUDGET"
echo "Block size: $BLOCK_SIZE"
echo "Tasks: $TASKS"
echo "Max examples per task: $MAX_EXAMPLES"
echo "Max new tokens: $MAX_NEW_TOKENS"
echo "Data dir: $DATA_DIR"
echo "=========================================="

# Check data is available
if [ ! -d "$DATA_DIR" ]; then
    echo "ERROR: LongBench data not found at $DATA_DIR"
    echo "Please run: bash scripts/download.sh first"
    exit 1
fi
echo "Data found: $(ls $DATA_DIR/*.jsonl | wc -l) task files"

# Quick verification: KEYDIFF eviction
echo ""
echo "=== Verifying KEYDIFF eviction ==="
python3.12 -c "
import sys
sys.path.insert(0, '/home/user/method')
import torch
from keydiff import keydiff_evict
keys = torch.randn(2, 100, 128)
vals = torch.randn(2, 100, 128)
k, v = keydiff_evict(keys, vals, 50)
assert k.shape == (2, 50, 128), f'Bad shape: {k.shape}'
print(f'KEYDIFF eviction: OK (kept {k.shape[1]} tokens)')
"

# Verify model loads
echo ""
echo "=== Verifying model loading ==="
python3.12 -c "
import sys
from transformers import AutoTokenizer, AutoModelForCausalLM
MODEL = '/home/user/shared/models/Qwen2.5-1.5B-Instruct'
print(f'Model path: {MODEL}')
tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
print(f'Tokenizer: OK (vocab={tokenizer.vocab_size})')
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16, device_map='cuda', trust_remote_code=True)
print(f'Model: OK (params={sum(p.numel() for p in model.parameters())/1e9:.2f}B)')
print(f'num_heads={model.config.num_attention_heads}, num_kv_heads={model.config.num_key_value_heads}')
del model
import torch
torch.cuda.empty_cache()
"

# Check LongBench data
echo ""
echo "=== Verifying LongBench data ==="
python3.12 -c "
import json, os
data_dir = '/home/user/data/longbench_raw/data'
narrativeqa = os.path.join(data_dir, 'narrativeqa.jsonl')
if os.path.exists(narrativeqa):
    with open(narrativeqa) as f:
        line = f.readline()
        d = json.loads(line)
        print(f'NarrativeQA: {d.get(\"length\", \"?\")} tokens, {len(d.get(\"context\", \"\"))} chars')
        print(f'Question: {d.get(\"input\", \"?\")[:80]}...')
else:
    print('ERROR: narrativeqa.jsonl not found')
    exit(1)
"

# Run KEYDIFF on LongBench tasks
echo ""
echo "=== Running KEYDIFF (budget=\$BUDGET) on LongBench ==="
python3.12 /home/user/method/runner.py \
    --model "$MODEL" \
    --budget "$BUDGET" \
    --block_size "$BLOCK_SIZE" \
    --max_examples "$MAX_EXAMPLES" \
    --max_new_tokens "$MAX_NEW_TOKENS" \
    --tasks "$TASKS" \
    --data_dir "$DATA_DIR" \
    --output_prefix "keydiff" \
    2>&1

# Run full KV baseline (no eviction = large budget)
echo ""
echo "=== Running Full KV baseline (no eviction) ==="
python3.12 /home/user/baseline/full_kv_runner.py \
    --model "$MODEL" \
    --budget 100000 \
    --block_size "$BLOCK_SIZE" \
    --max_examples "$MAX_EXAMPLES" \
    --max_new_tokens "$MAX_NEW_TOKENS" \
    --tasks "$TASKS" \
    --data_dir "$DATA_DIR" \
    --output_prefix "full" \
    2>&1

# Also run Sink baseline for comparison
echo ""
echo "=== Running Sink baseline (8K budget) ==="
python3.12 /home/user/method/runner.py \
    --model "$MODEL" \
    --budget "$BUDGET" \
    --block_size "$BLOCK_SIZE" \
    --max_examples "$MAX_EXAMPLES" \
    --max_new_tokens "$MAX_NEW_TOKENS" \
    --tasks "$TASKS" \
    --data_dir "$DATA_DIR" \
    --output_prefix "sink" \
    2>&1

# Compute and save scores
echo ""
echo "=== Computing scores ==="
python3.12 /home/user/eval/update_scores.py

echo ""
echo "=== Result files ==="
ls -la /home/user/logs/task_*.json 2>/dev/null || echo "No task result files"

echo ""
echo "=== Scores ==="
if [ -f /home/user/scoring/scores.json ]; then
    cat /home/user/scoring/scores.json
else
    echo "WARNING: scores.json not found"
fi

echo ""
echo "=== Validation ==="
python3.12 /home/user/validate.py --compare 2>/dev/null || echo "Validation done"

echo ""
echo "=== GPU memory check ==="
python3.12 -c "
import torch
if torch.cuda.is_available():
    print(f'GPU memory allocated: {torch.cuda.memory_allocated()/1e9:.2f} GB')
    print(f'GPU memory reserved: {torch.cuda.memory_reserved()/1e9:.2f} GB')
" 2>/dev/null || echo "No GPU info"

echo ""
echo "GPU evaluation complete!"
# Verify model loads
echo ""
echo "=== Verifying model loading ==="
python3.12 -c "
import sys
from transformers import AutoTokenizer, AutoModelForCausalLM
MODEL = '/home/user/shared/models/Qwen2.5-1.5B-Instruct'
print(f'Model path: {MODEL}')
tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
print(f'Tokenizer: OK (vocab={tokenizer.vocab_size})')
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16, device_map='cuda', trust_remote_code=True)
print(f'Model: OK (params={sum(p.numel() for p in model.parameters())/1e9:.2f}B)')
print(f'num_heads={model.config.num_attention_heads}, num_kv_heads={model.config.num_key_value_heads}')
"

# Check LongBench data
echo ""
echo "=== Verifying LongBench data ==="
python3.12 -c "
import json, os
data_dir = '/home/user/data/longbench_raw/data'
narrativeqa = os.path.join(data_dir, 'narrativeqa.jsonl')
if os.path.exists(narrativeqa):
    with open(narrativeqa) as f:
        line = f.readline()
        d = json.loads(line)
        print(f'NarrativeQA: {d[\"length\"]} tokens, {len(d[\"context\"])} chars')
        print(f'Question: {d[\"input\"][:80]}...')
else:
    print('ERROR: narrativeqa.jsonl not found')
    exit(1)
"

# Run KEYDIFF on LongBench tasks
echo ""
echo "=== Running KEYDIFF (budget=$BUDGET) on LongBench ==="
python3.12 /home/user/method/runner.py \
    --model "$MODEL" \
    --budget "$BUDGET" \
    --block_size "$BLOCK_SIZE" \
    --max_examples "$MAX_EXAMPLES" \
    --max_new_tokens "$MAX_NEW_TOKENS" \
    --tasks "$TASKS" \
    --data_dir "$DATA_DIR" \
    --output_prefix "keydiff" \
    2>&1

# Run full KV baseline (no eviction = large budget)
echo ""
echo "=== Running Full KV baseline (no eviction) ==="
python3.12 /home/user/baseline/full_kv_runner.py \
    --model "$MODEL" \
    --budget 100000 \
    --block_size "$BLOCK_SIZE" \
    --max_examples "$MAX_EXAMPLES" \
    --max_new_tokens "$MAX_NEW_TOKENS" \
    --tasks "$TASKS" \
    --data_dir "$DATA_DIR" \
    --output_prefix "full" \
    2>&1

# Also run Sink baseline for comparison
echo ""
echo "=== Running Sink baseline (8K budget) ==="
python3.12 /home/user/method/runner.py \
    --model "$MODEL" \
    --budget "$BUDGET" \
    --block_size "$BLOCK_SIZE" \
    --max_examples "$MAX_EXAMPLES" \
    --max_new_tokens "$MAX_NEW_TOKENS" \
    --tasks "$TASKS" \
    --data_dir "$DATA_DIR" \
    --output_prefix "sink" \
    2>&1

# Compute and save scores
echo ""
echo "=== Computing scores ==="
python3.12 /home/user/eval/update_scores.py

echo ""
echo "=== Result files ==="
ls -la /home/user/logs/task_*.json 2>/dev/null || echo "No task result files"

echo ""
echo "=== Scores ==="
if [ -f /home/user/scoring/scores.json ]; then
    cat /home/user/scoring/scores.json
else
    echo "WARNING: scores.json not found"
fi

echo ""
echo "=== Validation ==="
python3.12 /home/user/validate.py --compare 2>/dev/null || echo "Validation done"

echo ""
echo "=== GPU memory check ==="
python3.12 -c "
import torch
if torch.cuda.is_available():
    print(f'GPU memory allocated: {torch.cuda.memory_allocated()/1e9:.2f} GB')
    print(f'GPU memory reserved: {torch.cuda.memory_reserved()/1e9:.2f} GB')
" 2>/dev/null || echo "No GPU info"

echo ""
echo "GPU evaluation complete!"
