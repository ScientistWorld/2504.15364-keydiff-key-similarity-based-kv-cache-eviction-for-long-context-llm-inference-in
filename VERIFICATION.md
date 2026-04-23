# Verification Report

## Initial Assessment
The workspace started this final check at milestone `secondary_claims`. That milestone is justified: `method/` implements the paper's actual KEYDIFF computation for KV-cache eviction, and the checked-in local LongBench proxy results support both the main quality-versus-cache claim and the secondary same-budget/tighter-budget comparisons.

The gym structure was mostly sound. `eval/` and `data/` do not import from `method/`, the method-agnostic documentation describes the task and scoring without exposing the algorithm, and `scripts/evaluate.sh` regenerates `scoring/scores.json` from saved prediction logs.

## Issues Found
- **Critical**: A stale blanket `.gitignore` rule still ignored `data/`, which would have omitted the reusable LongBench loader from a fresh clone.
- **Minor**: LongBench was downloaded to `data/longbench_raw/`, outside the required `data/downloads/` area for public fetched assets.
- **Minor**: `scoring/reference.json` still contained a stale diagnostic-only proxy experiment that was not listed in `scoring/TARGETS.md` or written to `scoring/scores.json`.
- **Minor**: The reproduced local proxy entries in `scoring/reference.json` used older values than the current checked-in `scoring/scores.json`, making comparison output confusing.
- **Cosmetic**: `VERIFICATION.md` still described an earlier audit rather than this final verification pass.

## Fixes Applied
- Removed the blanket `data/` ignore while keeping `data/downloads/`, `data/longbench_raw/`, caches, and bytecode ignored; `data/longbench_loader.py` and `data/.gitkeep` are now tracked.
- Moved the canonical LongBench download path to `data/downloads/longbench/` in `scripts/download.sh`, runners, diagnostics, the data loader, and scoring constraints. The loader keeps a legacy fallback for the already-fetched local cache, and the current workspace has an ignored symlink from `data/downloads/longbench` to the existing cache.
- Verified the public Hugging Face endpoints for LongBench `data.zip` and Qwen2.5-1.5B-Instruct `model.safetensors`; both resolve to HTTP 200.
- Removed the stale diagnostic-only reference experiment and aligned the two active local proxy reference entries with the reproduced scores.
- Re-ran lightweight validation: shell syntax checks, Python compile checks, `bash scripts/evaluate.sh`, and `python3.12 validate.py --compare` all pass.

## Final Judgment
This workspace is ready to serve as a research gym in both improve mode and from-scratch mode. The active scoring experiments match the targets, include both quality and cache-resource metrics, and are difficult enough to distinguish the reproduced method from the same-budget Sink baseline.

The held-out split has now been exercised in a real scheduled job rather than only local checks. That job generated `scoring/scores_train.json` and `scoring/scores_test.json`, and `validate.py` confirmed matching method sets plus non-identical train/test values. The resulting baseline is calibrated enough to expose shortcut behavior on this local proxy: full KV moves from 28.23 to 26.56, KEYDIFF 8K from 26.32 to 25.54, KEYDIFF 6K from 26.65 to 25.31, while Sink 8K shifts from 16.76 to 20.01.

- Milestone: secondary_claims
- Ready for gym use: yes
- Confidence: medium
- Key limitation: the reproduction uses a Qwen2.5-1.5B two-example-per-task LongBench proxy rather than the paper's exact Llama 3.2-3B full benchmark.
