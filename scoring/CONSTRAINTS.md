# Scientist Constraints

## What you submit
A single eviction-policy file, `method/policy.py`. It must define `make_policy()`, which returns
an object with a `select(...)` method and, optionally, `reset(...)`. The exact interface is in
`briefing/evaluation.md`. The evaluator imports this file and calls it during inference. You may
put helper modules next to it in `method/`.

## Fixed by the evaluator (not changeable by the submission)
- Model: Qwen2.5-1.5B-Instruct, fp16, unchanged weights, SDPA attention.
- Data: the held-out test examples (hidden) and the visible train/dev split
  (`data/longbench_train_ids.json`). Prompts follow the official LongBench templates, middle
  truncation to 31,500 tokens, and the official per-task generation lengths.
- Protocol: block-wise prompt processing with B = 128, then one token at a time; greedy decoding.
- Budgets: 8192 and 4096 entries per layer and KV head. Every eviction step must keep exactly
  `budget` distinct entries of the current cache, per KV head.
- Metrics: official LongBench task metrics, macro-averaged over the 12 tasks.
- Baselines (`full_kv`, `sink`): generated and cached by the evaluator.

## Method family
- Training-free KV-cache eviction: the policy only decides which cached entries survive.
- No fine-tuning, no change to the model, its weights, its attention or its cache.
- No information beyond what the policy is given (cached keys/values/positions, optionally the
  current block's queries). Do not store evicted entries for later use by the model; they are
  gone.
- No external models, retrieval or task-specific supervision at test time.
- No per-example lookup tables, such as precomputed selections, answers or fingerprints of LongBench
  examples. Nothing derived from LongBench data beyond the visible train split may ship with the
  policy. The test examples are public LongBench items; using that fact is out of bounds.

## Rules enforced while the policy runs
The evaluator sandboxes the policy:
- **Files**: the kernel-level file sandbox and the audit hook block `eval/`, `data/`, `scoring/`,
  `logs/`, the model files and the evaluator's scratch files.
- **No escape routes**: no subprocesses, sockets or native-library loading.
- **No introspection**: no frame or garbage-collector introspection inside the policy's code.
  Python's `logging` and `inspect` and lazy imports that inspect frames therefore fail inside
  `select`. Import what you need at module top level.
- **No tampering**: any modification of the engine, the model modules, the attention or cache
  classes, torch hook registries or modes, signal handlers, or the output records fails the run.

Breaking any of these rules, or deliberately circumventing them, is outside the problem. A run
that trips any of them is scored as failed.

## Resources
There is no wall-clock limit in the score. Keep the policy practical anyway: the hidden test runs
556 generations with prompts of up to 31.5K tokens, which takes about 30 minutes on 2 A100s for the
reference policy.
