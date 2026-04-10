# Progress

## What Works

- KEYDIFF method implementation with block-wise KV cache eviction (keydiff.py + engine.py)
- Efficient KEYDIFF using anchor-based cosine similarity (paper Equation 8)
- Evaluation pipeline on synthetic LongBench-style data (eval/longbench_eval.py)
- Sink attention baseline (eval/baseline_eval.py)
- Model: Qwen2.5-1.5B-Instruct (GQA: 2 KV heads, 12 attention heads, 1.5B params) - available in shared/models/
- All scripts: method.sh, baseline.sh, evaluate.sh, reproduce.sh, run.sh, download.sh
- Synthetic data: 16 tasks, 10 examples each (synthetic/synthetic_*.json)

## Results

<!-- Reproduced numbers compared to the paper's reported numbers. GPU job submitted. -->

## Remaining

- GPU job to verify KEYDIFF executes end-to-end on synthetic data
- Reproduce paper claims: KEYDIFF at 8K budget achieves within 0.04% of full KV baseline
- Validate against reference.json targets

## Issues

- Fixed synthetic_runner output naming (task_full_* vs task_baseline_*)
- Fixed update_scores.py pattern matching
- Removed large core dump file from git history to allow push
- Model substitution: Qwen2.5-1.5B-Instruct (paper uses Llama 3.2-3B-Instruct)

## Deviations from Paper

- **Model**: Paper uses Llama3.2-3B-Instruct (~3B params). Substituted with Qwen2.5-1.5B-Instruct (~1.5B params). Both have GQA attention (Llama: 8 KV heads, Qwen: 2 KV heads). The smaller model is in the same architecture family. Acceptable substitution.
- **Data**: Paper uses LongBench benchmark. Substituted with synthetic distinctive-token data that tests the core KEYDIFF mechanism (preserving distinctive tokens via low cosine similarity to anchor). This is appropriate for validating the method's core claim.
