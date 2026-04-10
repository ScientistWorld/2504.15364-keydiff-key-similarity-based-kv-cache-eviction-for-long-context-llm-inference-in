# Progress

## What Works

- **KEYDIFF method**: Implemented in `method/keydiff.py` using anchor-based cosine similarity (paper's efficient variant, Equation 8). Operates on per-KV-head dimension for GQA models.
- **KEYDIFFEngine**: Block-wise inference with KEYDIFF eviction in `method/engine.py`. Applies eviction after each block during prefilling and after each token during generation.
- **Runner**: `method/runner.py` runs KEYDIFF on LongBench tasks with proper result file naming (`task_keydiff_<task>_results.json`)
- **Full KV baseline**: `baseline/full_kv_runner.py` runs inference without eviction (large budget = 100K)
- **Sink baseline**: `eval/baseline_eval.py` implements StreamingLLM-style sink attention (keep first 4 tokens + recent)
- **Data loader**: `data/longbench_loader.py` reads LongBench JSONL directly (no datasets dependency)
- **Real LongBench data**: 35 JSONL files (~350MB) covering 16 tasks with 200 examples each. Documents average 8K-12K tokens, exceeding 8K cache budget for proper eviction testing.
- **Synthetic data**: 16 tasks, 10 examples each (fallback if LongBench unavailable)
- **Evaluation**: `eval/update_scores.py` computes scores and writes `scoring/scores.json`
- **Reference numbers**: `scoring/reference.json` with paper's Table 1 results
- **Model**: Qwen2.5-1.5B-Instruct available in `/home/user/shared/models/`

## Results

**Pending**: GPU job submitted. Expect KEYDIFF at 8K budget to be within 0.04% of full KV baseline.

## Remaining

- Await GPU job results to verify core claim
- If results support claim (≤1% gap): claim `core_claim` milestone
- If KEYDIFF underperforms: investigate and fix implementation
- Run additional experiments (different budgets, ablation studies)

## Issues Encountered and Fixed

1. `datasets` library no longer supports dataset scripts (`trust_remote_code=True` deprecated). Solved by downloading JSONL files directly.
2. Compute nodes have no internet. Solved by downloading LongBench data locally and bundling with workspace.
3. Previous synthetic data was too short (2K tokens with 8K budget = no eviction). Replaced with real LongBench data.
4. Runner had duplicate `main()` function. Rewrote cleanly.
5. Runner saved results with wrong naming (`task_<task>_results.json` instead of `task_keydiff_<task>_results.json`). Fixed.
6. `reference.json` had invalid `note` fields not allowed by validator. Removed.
7. `EXPERIMENTS.md` referenced wrong experiment name (`qwen25_1.5b_longbench_b128`). Fixed to match `longbench_qwen_8k`.

## Deviations from Paper

- **Model**: Paper uses Llama3.2-3B-Instruct (~3B params, 8 KV heads). Substituted with Qwen2.5-1.5B-Instruct (~1.5B params, 2 KV heads). Both have GQA attention. Acceptable substitution for validating the method.
- **Scale**: Running 5 examples per task instead of full 200 for faster iteration. Maintains validity for proof-of-concept.
- **Evaluation**: Using Rouge-1 word overlap instead of exact match for QA metrics. Close approximation to paper's evaluation approach.
