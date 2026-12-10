# Evaluation Targets

Both experiments score the submitted KV-cache eviction policy (`method/policy.py`, result key
`eviction_policy`) on the same held-out set of 278 long-prompt LongBench examples
(12 English tasks, every prompt ≥ 10K tokens, middle-truncated to 31.5K), with
Qwen2.5-1.5B-Instruct, block-wise prompt processing (B = 128) and greedy decoding.
The evaluator runs the model and the policy itself; it also owns two baselines that are
reported next to the submission: `full_kv` (no eviction) and `sink` (first 4 + most recent
entries, same budget).

## Primary: longbench_long_8k (weight 0.5)
- **Operating point**: hard cache budget of 8192 entries per layer and KV head, enforced after every
  block and every generated token.
- **Metric**: `average` — macro average over the 12 tasks of the official LongBench metric (0–100).
  Coefficient 1.0, higher is better.
- **Target**: stay close to `full_kv` while clearly beating `sink` at the same budget.
  Reference (`eviction_policy` as shipped): 40.53; `full_kv` 41.75; `sink` 35.58.

## Primary: longbench_long_4k (weight 0.5)
- **Operating point**: hard cache budget of 4096 entries per layer and KV head (8× smaller than the
  longest prompts).
- **Metric**: `average`, coefficient 1.0, higher is better.
- **Target**: the tight-budget regime, where the reference falls well short of `full_kv`
  (33.49 vs 41.75; `sink` 31.41). There is measured headroom here: a stronger policy variant
  gains about +2.7 points over the reference, well beyond the CI.

## Constraint (both experiments)
- **Hard cache budget**: after every eviction step each layer/KV-head cache holds exactly `budget`
  distinct entries of the current cache. It is enforced by the evaluator's engine, not
  self-reported. Any violation fails the run, and so does any error, missing output or interface
  breach. The same holds for any tampering with the evaluator, its files or its objects. A failed
  run gets the worst value in every metric of every experiment: `average` 0, category averages 0,
  `gap_to_full_kv` 100.

## Diagnostics (coefficient 0)
- `gap_to_full_kv`: `full_kv` average minus this entry's average on the same examples (lower is better).
- Category averages: `single_doc_qa`, `multi_doc_qa`, `summarization`, `few_shot`,
  `synthetic_retrieval`, `code`.

## Noise and comparisons
Decoding is greedy and deterministic, so seed spread is 0. The remaining noise is the choice of
test examples. The evaluator logs paired, task-stratified bootstrap 90% CIs (submission − full_kv,
submission − sink) in `logs/eval_<split>_details.json`. On this test, paired differences of about
±1.5 (8K) and ±2.5 (4K) points are resolved.

Greedy fp16 decoding depends slightly on the GPU type: the reference scores 40.53 / 33.49 on
H100 (the values in `scores_test.json`) and 40.49 / 32.88 on A100. Compare attempts on the same
GPU type.

## Paper reference context
`scoring/reference.json` keeps the paper's own LongBench numbers (Llama-3.2-3B / Llama-3.1-8B,
Table 1) unchanged under `_paper_reported`. They are not targets of this scaled setup (smaller model,
long-prompt subset of 12 tasks).
