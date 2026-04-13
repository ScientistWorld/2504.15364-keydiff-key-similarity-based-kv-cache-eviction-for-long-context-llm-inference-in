#!/bin/bash
# Diagnostic: mimic runner.py EXACT code path per-example.
# The standalone diagnostic worked. This mimics runner.py's per-example loop.

set -e
cd /home/user
export PYTHONPATH="/home/user/lib/python3.12/site-packages:${PYTHONPATH}"
export HF_HOME="${HF_HOME:-/dev/shm/hf_home}"
export CUDA_MODULE_LOADING=LAZY

MODEL="/home/user/shared/models/Qwen2.5-1.5B-Instruct"
DATA_DIR="/home/user/data/longbench_raw/data"

mkdir -p /home/user/logs

python3.12 << 'PYEOF' 2>&1 | tee /home/user/logs/diagnostic_output.txt
import sys, json, torch, gc
sys.path.insert(0, '/home/user/method')
sys.path.insert(0, '/home/user/data')
from transformers import AutoModelForCausalLM, AutoTokenizer
from engine import KEYDIFFEngine
from longbench_loader import load_longbench_task, get_prompt_and_answer

MODEL = '/home/user/shared/models/Qwen2.5-1.5B-Instruct'
DATA_DIR = '/home/user/data/longbench_raw/data'
LOG = '/home/user/logs/diagnostic_output.txt'

def log(msg):
    print(msg)
    with open(LOG, 'a') as f:
        f.write(str(msg) + '\n')

log('=== Loading model ===')
engine = KEYDIFFEngine(
    model_name=MODEL,
    budget=8192,
    block_size=128,
    device='cuda',
    torch_dtype=torch.float16,
    eviction='keydiff',
)
log(f'Model loaded.')

# Task config (same as runner.py)
TASK_CONFIG = {
    "narrativeqa": {"metric": "rouge", "max_input": 8192},
    "hotpotqa": {"metric": "f1", "max_input": 8192},
}

def postprocess_qa(prediction):
    prediction = prediction.strip()
    if "Final Answer:" in prediction:
        prediction = prediction.split("Final Answer:")[-1].strip()
    for x in [".", ",", "!", "?", ")", "]", "}"]:
        if prediction.endswith(x):
            prediction = prediction[:-1].strip()
    return prediction

def compute_metric(prediction, answer, metric):
    if metric == "rouge":
        pred_words = set(prediction.lower().split())
        if isinstance(answer, list):
            ans_text = " ".join(answer)
        else:
            ans_text = str(answer)
        ans_words = set(ans_text.lower().split())
        if not ans_words:
            return 0.0
        return len(pred_words & ans_words) / len(ans_words)
    elif metric == "f1":
        pred_tokens = prediction.lower().split()
        if isinstance(answer, list):
            ans_tokens = " ".join(answer).lower().split()
        else:
            ans_tokens = str(answer).lower().split()
        if not ans_tokens:
            return 0.0
        common = set(pred_tokens) & set(ans_tokens)
        if not common:
            return 0.0
        precision = len(common) / len(pred_tokens) if pred_tokens else 0
        recall = len(common) / len(ans_tokens)
        if precision + recall == 0:
            return 0.0
        return 2 * precision * recall / (precision + recall)
    return 0.0

# ===== Run narrativeqa — EXACT runner.py code path =====
log('\n=== TEST: runner.py EXACT code path for narrativeqa ===')
task_name = "narrativeqa"
config = TASK_CONFIG[task_name]

examples = load_longbench_task(task_name, data_dir=DATA_DIR)
examples = examples[:3]  # 3 examples

results = []
for i, example in enumerate(examples):
    log(f'\n--- Example {i} ---')
    info = get_prompt_and_answer(example, task_name)
    prompt = info["prompt"]

    # EXACT same tokenization as runner.py
    input_ids = engine.tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=8192,
    )["input_ids"].to(engine.device)

    log(f'  Tokenized: {input_ids.shape[1]} tokens')

    try:
        # EXACT same call as runner.py
        generated_ids = engine.generate_blockwise(
            input_ids,
            max_new_tokens=10,
            temperature=0.0,
        )
        prediction = engine.tokenizer.decode(generated_ids, skip_special_tokens=True)
        log(f'  generated_ids: {generated_ids}')
        log(f'  decoded: "{prediction}"')
    except Exception as e:
        log(f'  Exception: {e}')
        import traceback
        traceback.print_exc()
        prediction = ""

    # Postprocess
    if config["metric"] in ["f1", "acc"]:
        prediction = postprocess_qa(prediction)

    # Compute score
    score = compute_metric(prediction, info["answer"], config["metric"])
    log(f'  score: {score:.4f}')

    results.append({
        "task": task_name,
        "example_id": i,
        "prompt_length": input_ids.shape[1],
        "prediction": prediction,
        "answer": info["answer"] if isinstance(info["answer"], str) else str(info["answer"]),
        "score": score,
        "generated_ids": generated_ids,
    })

# Save per-example results
with open(f'/home/user/logs/task_diag_narrativeqa_results.json', 'w') as f:
    json.dump(results, f)

log(f'\nResults: {len(results)} examples')
for r in results:
    log(f'  ex{r["example_id"]}: pred="{r["prediction"]}" (len={len(r["prediction"])}), score={r["score"]:.4f}')
    log(f'  gen_ids={r["generated_ids"]}')

# Also test: does the engine's generate_no_eviction work?
log('\n=== TEST: generate_no_eviction ===')
example = examples[0]
info = get_prompt_and_answer(example, task_name)
input_ids = engine.tokenizer(
    info["prompt"],
    return_tensors="pt",
    truncation=True,
    max_length=8192,
)["input_ids"].to(engine.device)

gen_ids2 = engine.generate_no_eviction(input_ids, max_new_tokens=10, temperature=0.0)
log(f'generate_no_eviction gen_ids: {gen_ids2}')
log(f'generate_no_eviction text: "{engine.tokenizer.decode(gen_ids2)}"')

log('\n=== ALL TESTS COMPLETE ===')

PYEOF

echo ""
echo "=== DIAGNOSTIC RESULTS ==="
if [ -f /home/user/logs/task_diag_narrativeqa_results.json ]; then
    python3.12 -c "
import json
with open('/home/user/logs/task_diag_narrativeqa_results.json') as f:
    d = json.load(f)
for r in d:
    print(f'example {r[\"example_id\"]}: pred=\"{r[\"prediction\"]}\" (len={len(r[\"prediction\"])}), gen_ids={r[\"generated_ids\"]}, score={r[\"score\"]:.4f}')
"
else
    echo "WARNING: task_diag_narrativeqa_results.json not found"
fi