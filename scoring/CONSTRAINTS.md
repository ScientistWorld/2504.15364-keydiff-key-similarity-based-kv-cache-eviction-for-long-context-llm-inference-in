# Scientist Constraints

## Model
The local reproducible benchmark is constrained to Qwen2.5-1.5B-Instruct because it fits the available budget for repeated block-wise evaluation and is the model used by the checked-in proxy results.
- No fine-tuning or weight updates
- No architecture changes
- No substitution with a larger model when claiming improvement on the local proxy experiments

## Data
The scientist must evaluate on the local copy of LongBench test data in `data/downloads/longbench/data/`.
- Use only the English LongBench tasks included by this environment
- Do not add external retrieval, extra supervision, or auxiliary datasets

## Evaluation Protocol
- Block-wise prompt processing with `B=128`
- Greedy decoding
- The same task subset and max-new-token setting as the scored experiment being compared
- Official LongBench metrics as implemented in `eval/longbench_metrics.py`

## Method Family
The scientist must stay within the paper's problem family: training-free KV-cache eviction during block-wise long-context inference.
- Eviction decisions must be made while respecting the hard cache budget after each block
- Methods must not fine-tune or modify the language model
- Methods must preserve a valid causal-cache ordering for retained tokens

## Resource Constraint
The claimed improvement must not come from relaxing the cache budget.
- If comparing against the scored 8K budgeted method, stay at `cache_budget_tokens=8192`
- If comparing against the scored 6K budgeted method, stay at `cache_budget_tokens=6144`
- Keep the same task subset, model, block size, decoding, and cache budget as the scored result being compared.
