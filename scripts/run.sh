#!/bin/bash
# Standalone diagnostic: test block-wise generation with file-based output.
# Writes all diagnostic output to files so we can inspect after job completes.

set -e
cd /home/user
export PYTHONPATH="/home/user/lib/python3.12/site-packages:${PYTHONPATH}"
export HF_HOME="${HF_HOME:-/dev/shm/hf_home}"
export CUDA_MODULE_LOADING=LAZY

MODEL="/home/user/shared/models/Qwen2.5-1.5B-Instruct"
DATA_DIR="/home/user/data/longbench_raw/data"

mkdir -p /home/user/logs

LOG=/home/user/logs/diagnostic_output.txt
> "$LOG"

echo "=== KEYDIFF DIAGNOSTIC ===" | tee -a "$LOG"
echo "Start time: $(date)" | tee -a "$LOG"

python3.12 << 'PYEOF' 2>&1 | tee -a "$LOG"
import sys, json, torch
sys.path.insert(0, '/home/user/method')
sys.path.insert(0, '/home/user/data')
from transformers import AutoModelForCausalLM, AutoTokenizer
from engine import KEYDIFFEngine

MODEL = '/home/user/shared/models/Qwen2.5-1.5B-Instruct'
LOG_FILE = '/home/user/logs/diagnostic_output.txt'

def log(msg):
    print(msg)
    with open(LOG_FILE, 'a') as f:
        f.write(msg + '\n')

log('=== Loading model ===')
engine = KEYDIFFEngine(
    model_name=MODEL,
    budget=8192,
    block_size=128,
    device='cuda',
    torch_dtype=torch.float16,
    eviction='keydiff',
)
log(f'Model loaded. num_kv_heads={engine.num_kv_heads}, head_dim={engine.head_dim}')

# ===== Test 1: Simple short prompt =====
log('\n=== TEST 1: Short prompt (10 tokens) ===')
prompt = 'Hello, how are you today?'
tokens = engine.tokenizer(prompt, return_tensors='pt')
input_ids = tokens['input_ids'].to('cuda')
log(f'Input shape: {input_ids.shape}')

# Block-wise prefill
all_ids = input_ids.clone()
pkv = None
for bs in range(0, input_ids.shape[1], 128):
    be = min(bs + 128, input_ids.shape[1])
    out = engine.model(input_ids=all_ids[:, bs:be], past_key_values=pkv, use_cache=True)
    pkv = out.past_key_values
    log(f'  Block {bs}:{be}, KV len={pkv[0][0].shape[2]}')

# Manual generation
log('Manual 1-token-at-a-time generation:')
for step in range(5):
    out = engine.model(input_ids=all_ids[:, -1:], past_key_values=pkv, use_cache=True)
    pkv = out.past_key_values
    logits = out.logits[:, -1, :]
    tok = torch.argmax(logits, dim=-1).item()
    decoded = engine.tokenizer.decode([tok])
    log(f'  Step {step}: token_id={tok}, text="{decoded}", KV={pkv[0][0].shape[2]}')
    all_ids = torch.cat([all_ids, torch.tensor([[tok]], device='cuda')], dim=1)

result = all_ids[0, input_ids.shape[1]:].tolist()
gen_text = engine.tokenizer.decode(result)
log(f'Generated text: "{gen_text}"')
log(f'Generated token IDs: {result}')

# ===== Test 2: model.generate() =====
log('\n=== TEST 2: model.generate() ===')
gen_out = engine.model.generate(
    input_ids,
    max_new_tokens=5,
    do_sample=False,
    pad_token_id=engine.tokenizer.pad_token_id,
    eos_token_id=engine.tokenizer.eos_token_id,
)
gen_ids = gen_out[0].tolist()[input_ids.shape[1]:]
gen_text2 = engine.tokenizer.decode(gen_ids)
log(f'Generated: "{gen_text2}"')
log(f'Token IDs: {gen_ids}')

# ===== Test 3: LongBench narrativeqa =====
log('\n=== TEST 3: LongBench narrativeqa (first example) ===')
from longbench_loader import load_longbench_task, get_prompt_and_answer
examples = load_longbench_task('narrativeqa', data_dir='/home/user/data/longbench_raw/data')
example = examples[0]
info = get_prompt_and_answer(example, 'narrativeqa')
prompt_text = info['prompt']

# Truncate to 2048 tokens
tokens = engine.tokenizer(prompt_text, return_tensors='pt', truncation=True, max_length=2048)
input_ids2 = tokens['input_ids'].to('cuda')
log(f'LongBench prompt: {input_ids2.shape[1]} tokens')

# Block-wise prefill
all_ids2 = input_ids2.clone()
pkv2 = None
for bs in range(0, input_ids2.shape[1], 128):
    be = min(bs + 128, input_ids2.shape[1])
    out = engine.model(input_ids=all_ids2[:, bs:be], past_key_values=pkv2, use_cache=True)
    pkv2 = out.past_key_values

log(f'Prefill done. KV len={pkv2[0][0].shape[2]}')

# Manual generation with KEYDIFF
gen_ids3 = []
for step in range(10):
    out = engine.model(input_ids=all_ids2[:, -1:], past_key_values=pkv2, use_cache=True)
    pkv2 = out.past_key_values
    logits = out.logits[:, -1, :]

    if pkv2[0][0].shape[2] > engine.budget:
        pkv2 = engine._apply_eviction(pkv2)
        log(f'  Step {step}: after eviction, KV={pkv2[0][0].shape[2]}')

    tok = torch.argmax(logits, dim=-1).item()
    decoded = engine.tokenizer.decode([tok])
    log(f'  Step {step}: token_id={tok}, text="{decoded}"')
    gen_ids3.append(tok)
    all_ids2 = torch.cat([all_ids2, torch.tensor([[tok]], device='cuda')], dim=1)

    if tok == engine.tokenizer.eos_token_id:
        log('  EOS reached')
        break

gen_text3 = engine.tokenizer.decode(gen_ids3)
log(f'\nGenerated text: "{gen_text3}"')
log(f'Expected answer: "{info["answer"]}"')

# Save results
results = {
    'test1_short': {
        'prompt_len': input_ids.shape[1],
        'generated_text': gen_text,
        'generated_ids': result,
    },
    'test2_generate': {
        'prompt_len': input_ids.shape[1],
        'generated_text': gen_text2,
        'generated_ids': gen_ids,
    },
    'test3_longbench': {
        'prompt_len': input_ids2.shape[1],
        'generated_text': gen_text3,
        'generated_ids': gen_ids3,
        'answer': info['answer'],
    }
}

with open('/home/user/logs/diagnostic_results.json', 'w') as f:
    json.dump(results, f, indent=2)

log('\nResults saved to /home/user/logs/diagnostic_results.json')
log('All tests complete!')

PYEOF

echo "" | tee -a "$LOG"
echo "=== END DIAGNOSTIC ===" | tee -a "$LOG"
echo "End time: $(date)" | tee -a "$LOG"

echo ""
echo "=== DIAGNOSTIC RESULTS ==="
if [ -f /home/user/logs/diagnostic_results.json ]; then
    python3.12 -c "
import json
with open('/home/user/logs/diagnostic_results.json') as f:
    d = json.load(f)
for name, data in d.items():
    print(f'{name}:')
    print(f'  prompt_len: {data.get(\"prompt_len\")}')
    print(f'  generated_text: \"{data.get(\"generated_text\", \"\")[:100]}\"')
    print(f'  generated_ids: {data.get(\"generated_ids\", [])}')
    if 'answer' in data:
        print(f'  answer: \"{data[\"answer\"]}\"')
"
else
    echo "WARNING: diagnostic_results.json not found"
fi