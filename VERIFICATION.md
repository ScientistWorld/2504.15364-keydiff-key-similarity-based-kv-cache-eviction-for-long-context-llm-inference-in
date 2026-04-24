# Verification Report

## Initial Assessment
The workspace entered final verification at the claimed `core_claim_plus` milestone with a real method implementation, valid local proxy results, and a mostly complete gym package. The main remaining risk was not algorithmic correctness; it was rubric quality. The checked-in experiments are usable, but the proxy scoring still double-counted cache budget and assigned nonzero coefficients to diagnostic metrics that were zero across the recorded `scores.json` baseline.

The strongest checked-in evidence still supports the paper's core quality-versus-cache claim on the local Qwen2.5-1.5B LongBench proxy, plus an added tighter-budget and same-budget Sink comparison. That justifies `core_claim_plus`, but not a broader paper-scale claim.

## Issues Found
- **Major**: The proxy scoring rubric double-counted the memory constraint by scoring both `cache_budget_tokens` and the equivalent derived metric `kv_cache_reduction_pct`.
- **Major**: The proxy rubric gave nonzero weight to `min_task_score` and `retrieval_task_score` even though those metrics are `0.0` for every method in the checked-in `scores.json` baseline, making them unsuitable as current optimization targets.
- **Minor**: `scoring/TARGETS.md` did not clearly distinguish scored metrics from tracked diagnostics, which made the gym incentives harder to audit.
- **Minor**: `scoring/CONSTRAINTS.md` still explained the fixed proxy model in terms of local shared storage rather than the portable checked-in benchmark definition.

## Fixes Applied
- Kept the milestone at `core_claim_plus`.
- Tightened `scoring/reference.json` so the gym now scores the proxy experiments on `average`, the explicit cache-budget constraint, and a modest dispersion penalty, while leaving derived or currently non-informative diagnostics present but unscored.
- Updated `scoring/TARGETS.md` to separate scored constraints from tracked diagnostics so future scientist agents can see exactly what affects ranking.
- Updated `scoring/CONSTRAINTS.md` to describe the fixed proxy model in portable benchmark terms rather than as a machine-local storage convenience.
- Re-checked portability and scoring integrity:
  - `validate.py --compare` passes.
  - `scripts/download.sh` is self-contained and its Hugging Face URLs resolve to HTTP 200.
  - No committed `shared/` paths appear under `method/`, `eval/`, `baseline/`, or `scripts/`.
  - `eval/` does not import from `method/`.
  - The train/test split artifacts are present, method-agnostic, and produce differentiated scores.
- Replaced this report with an up-to-date final verification record and switched `action.yaml` to the correct terminal `done` state.

## Final Judgment
This workspace is ready to serve as a research gym at the verified `core_claim_plus` level. Improve mode works: a future agent can modify the eviction policy and be scored through the existing `eval/` and `scripts/evaluate*.sh` interface. From-scratch mode is also viable because the problem definition, evaluation description, and scored experiment summaries stay method-safe and do not expose the implementation details of KEYDIFF.

The main limitation is scope, not correctness. The scored benchmark is anchored to the checked-in Qwen2.5-1.5B LongBench proxy, and the broader paper-scale Llama reproductions remain reference-only context in `scoring/reference.json`. That makes the current workspace a legitimate but narrower gym than the full paper.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: the gym is validated on a local Qwen2.5-1.5B LongBench proxy rather than the paper's full Llama-based benchmark scale
