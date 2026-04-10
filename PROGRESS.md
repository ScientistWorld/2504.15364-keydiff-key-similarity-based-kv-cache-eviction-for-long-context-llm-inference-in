# Progress

## What Works

- **KEYDIFF method**: Implemented in `method/keydiff.py` using anchor-based cosine similarity (paper's efficient variant, Equation 8). Operates on per-KV-head dimension for GQA models.
- **KEYDIFFEngine**: Block-wise inference with KEYDIFF eviction in `method/engine.py`. Applies eviction after each block during prefilling and after each token during generation.
- **Sink eviction**: Implemented in `method/engine.py` as `sink_evict()`. Keeps first N sink tokens + recent tokens, mimicking StreamingLLM.
- **Runner**: `method/runner.py` runs KEYDIFF or Sink eviction on LongBench tasks with proper result file naming (`task_<prefix>_<taskname>_results.json`). Supports `--eviction keydiff|sink` argument.
- **Full KV baseline**: `baseline/full_kv_runner.py` runs inference without eviction (large budget = 100K).
- **Data loader**: `data/longbench_loader.py` reads LongBench JSONL directly (no datasets dependency).
- **Real LongBench data**: 34 JSONL files (~350MB) covering 16 tasks with 200 examples each. Documents average 8K-12K tokens, exceeding 8K cache budget for proper eviction testing.
- **Evaluation**: `eval/update_scores.py` computes scores and writes `scoring/scores.json`.
- **Reference numbers**: `scoring/reference.json` with paper's Table 1 results.
- **Model**: Qwen2.5-1.5B-Instruct available in `/home/user/shared/models/`.

## Results

**Pending**: GPU job submitted. Expect KEYDIFF at 8K budget to be within 1% of full KV baseline.

## Remaining

- Await GPU job results to verify core claim
- If results support claim (≤1% gap): claim `core_claim` milestone
- If KEYDIFF underperforms: investigate and fix implementation
- Run additional experiments (different budgets, ablation studies)

## Issues Encountered and Fixed

1. `datasets` library no longer supports dataset scripts. Solved by downloading JSONL files directly.
2. Compute nodes have no internet. Solved by downloading LongBench data locally.
3. Synthetic data was too short (2K tokens with 8K budget = no eviction). Replaced with real LongBench data.
4. Runner had duplicate `main()` function. Rewrote cleanly.
5. Runner saved results with wrong naming. Fixed.
6. `reference.json` had invalid `note` fields not allowed by validator. Removed.
7. Sink eviction in `engine.py` had dimension broadcasting bug. Fixed.
8. Sink baseline in `eval/baseline_eval.py` used `load_dataset` (requires internet). Rewritten to use local JSONL files.
9. Container setup timeout: Previous build timed out. Setup.sh now has fast-path check.

## Deviations from Paper

- **Model**: Paper uses Llama3.2-3B-Instruct (~3B params). Substituted with Qwen2.5-1.5B-Instruct (~1.5B params). Both have GQA attention. Acceptable substitution.
- **Scale**: Running 10 examples per task instead of full 200 for faster iteration.
- **Tasks**: Running 10 representative tasks instead of full 16.
- **Evaluation**: Using Rouge-1 word overlap instead of exact match for QA metrics.
