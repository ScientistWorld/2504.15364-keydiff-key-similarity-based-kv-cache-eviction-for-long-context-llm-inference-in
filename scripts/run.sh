#!/bin/bash
# Diagnostic GPU job: test KEYDIFF block-wise generation with varying input lengths.
#
# Previous job showed ALL predictions empty at max_input=8192.
# This job tests if the issue is:
#   (a) Always broken for block-wise processing
#   (b) Only happens at certain input lengths
#   (c) A specific memory/attention issue
#
# Tests: small (500 tokens), medium (2K tokens), larger (6K tokens), all with 10 new tokens.
# Also tests Full KV with 6K tokens for comparison.

set -e
cd /home/user
export PYTHONPATH="/home/user/lib/python3.12/site-packages:${PYTHONPATH}"
export HF_HOME="${HF_HOME:-/dev/shm/hf_home}"
export CUDA_MODULE_LOADING=LAZY

mkdir -p /home/user/logs /home/user/scoring

MODEL="/home/user/shared/models/Qwen2.5-1.5B-Instruct"

echo "=== PYTHON ENVIRONMENT ==="
python3.12 -c "import torch; print('torch:', torch.__version__, 'CUDA:', torch.cuda.is_available())"
python3.12 -c "import transformers; print('transformers:', transformers.__version__)"
python3.12 -c "import sympy; print('sympy:', sympy.__version__)"
echo ""

echo "=== GPU INFO ==="
python3.12 -c "import torch; print('GPU:', torch.cuda.get_device_name(0)); print('Memory:', torch.cuda.get_device_properties(0).total_memory / 1e9, 'GB')"
echo ""

# Test KEYDIFF at different input lengths
for INPUT_LEN in 500 2048 4096 6144; do
    echo ""
    echo "========== KEYDIFF INPUT=$INPUT_LEN =========="
    python3.12 /home/user/method/runner.py \
        --model "$MODEL" \
        --budget 8192 \
        --block_size 128 \
        --max_examples 2 \
        --max_new_tokens 10 \
        --tasks "narrativeqa" \
        --data_dir "/home/user/data/longbench_raw/data" \
        --output_prefix "kd_${INPUT_LEN}" \
        --eviction "keydiff" \
        --input_length $INPUT_LEN \
        2>&1
done

# Test Full KV at 6K for comparison
echo ""
echo "========== Full KV INPUT=6144 (budget=32K) =========="
python3.12 /home/user/method/runner.py \
    --model "$MODEL" \
    --budget 32768 \
    --block_size 128 \
    --max_examples 2 \
    --max_new_tokens 10 \
    --tasks "narrativeqa" \
    --data_dir "/home/user/data/longbench_raw/data" \
    --output_prefix "full_6k" \
    --eviction "keydiff" \
    --large_budget \
    --input_length 6144 \
    2>&1

echo ""
echo "========== DIAGNOSTIC RESULTS =========="
for prefix in kd_500 kd_2048 kd_4096 kd_6144 full_6k; do
    f="/home/user/logs/task_${prefix}_narrativeqa_results.json"
    if [ -f "$f" ]; then
        python3.12 -c "
import json
with open('$f') as fp:
    d = json.load(fp)
for r in d:
    pl = r.get('prompt_length', 0)
    pred = r.get('prediction', '')
    print(f'  $prefix: prompt_len={pl}, pred=\"{pred[:80] if pred else \"(empty)\"}\", score={r.get(\"score\", 0):.4f}')
"
    else
        echo "  $prefix: FILE NOT FOUND"
    fi
done

echo ""
echo "GPU diagnostic complete!"
