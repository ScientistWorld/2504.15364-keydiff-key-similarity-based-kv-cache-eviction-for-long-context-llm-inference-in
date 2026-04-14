# Scientist Constraints

## Model
The local reproducible benchmark is constrained to Qwen2.5-1.5B-Instruct because that model is already available in shared storage and fits the budget for repeated block-wise evaluation.
- No fine-tuning or weight updates
- No architecture changes
- No substitution with a larger model when claiming improvement on the local proxy experiments

## Data
The scientist must evaluate on the local copy of LongBench test data in `data/longbench_raw/data/`.
- Use only the English LongBench tasks included by this environment
- Do not add external retrieval, extra supervision, or auxiliary datasets

## Evaluation Protocol
- Block-wise prompt processing with `B=128`
- Greedy decoding
- The same task subset and max-new-token setting as the scored experiment being compared
- Official LongBench metrics as implemented in `eval/longbench_metrics.py`

## Method Family
The scientist must stay within the paper's approach family: KV-cache eviction driven by key geometry.
- Eviction decisions may not depend on materialized attention scores
- The method must operate during block-wise inference under a hard cache budget
- The method must preserve chronological cache order for retained tokens

## Resource Constraint
The claimed improvement must not come from relaxing the cache budget.
- If comparing against `keydiff_8k_qwen25_1.5b`, stay at `cache_budget_tokens=8192`
- If comparing against `keydiff_6k_qwen25_1.5b`, stay at `cache_budget_tokens=6144`
- If comparing against a variant in `proxy_longbench_qwen25_1p5b_keydiff_variants`, keep the same task subset, model, block size, decoding, and cache budget as the scored variant.
