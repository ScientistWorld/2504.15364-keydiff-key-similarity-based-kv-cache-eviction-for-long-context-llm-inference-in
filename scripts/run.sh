#!/bin/bash
# Minimal diagnostic: test block-wise prefilling + manual generation.
# Goal: find why generate_blockwise produces empty outputs.
#
# Test 1: Block-wise prefill only (no generation) - check KV cache state
# Test 2: Block-wise prefill + manual 1-token generation
# Test 3: Compare with model.generate() (should work)

set -e
cd /home/user
export PYTHONPATH="/home/user/lib/python3.12/site-packages:${PYTHONPATH}"
export HF_HOME="${HF_HOME:-/dev/shm/hf_home}"
export CUDA_MODULE_LOADING=LAZY

MODEL="/home/user/shared/models/Qwen2.5-1.5B-Instruct"
DATA_DIR="/home/user/data/longbench_raw/data"

mkdir -p /home/user/logs

echo "=== Loading model ==="
python3.12 -c "
import sys, json
sys.path.insert(0, '/home/user/method')
sys.path.insert(0, '/home/user/data')
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from engine import KEYDIFFEngine

print('Loading model...')
engine = KEYDIFFEngine(
    model_name='$MODEL',
    budget=8192,
    block_size=128,
    device='cuda',
    torch_dtype=torch.float16,
    eviction='keydiff',
)
print('Model loaded.')

# Test with a VERY short prompt
prompt_text = 'Hello, how are you? Please tell me about'
tokens = engine.tokenizer(prompt_text, return_tensors='pt')
input_ids = tokens['input_ids'].to('cuda')
print(f'Input: {input_ids.shape[1]} tokens')

# Block-wise prefilling
print('\\n=== Test 1: Block-wise prefill (B=128) ===')
all_ids = input_ids.clone()
pkv = None
for bs in range(0, input_ids.shape[1], 128):
    be = min(bs + 128, input_ids.shape[1])
    block = all_ids[:, bs:be]
    out = engine.model(input_ids=block, past_key_values=pkv, use_cache=True)
    pkv = out.past_key_values
    print(f'  Block {bs}:{be}, KV len = {pkv[0][0].shape[2]}')

print(f'\\n=== Test 2: Manual 1-token generation ===')
# Generate just 3 tokens manually
for step in range(3):
    out = engine.model(input_ids=all_ids[:, -1:], past_key_values=pkv, use_cache=True)
    pkv = out.past_key_values
    logits = out.logits[:, -1, :]
    tok = torch.argmax(logits, dim=-1).item()
    decoded = engine.tokenizer.decode([tok])
    print(f'  Step {step}: token={tok}, decoded=\"{decoded}\", KV len={pkv[0][0].shape[2]}')
    all_ids = torch.cat([all_ids, torch.tensor([[tok]], device='cuda')], dim=1)

print(f'\\nGenerated text: {engine.tokenizer.decode(all_ids[0, input_ids.shape[1]:].tolist())}')

# Test 3: model.generate()
print(f'\\n=== Test 3: model.generate() (should work) ===')
gen_out = engine.model.generate(
    input_ids,
    max_new_tokens=10,
    do_sample=False,
    pad_token_id=engine.tokenizer.pad_token_id,
    eos_token_id=engine.tokenizer.eos_token_id,
)
gen_text = engine.tokenizer.decode(gen_out[0][input_ids.shape[1]:].tolist())
print(f'Generated: \"{gen_text}\"')
" 2>&1

echo ""
echo "=== Diagnostic complete ==="