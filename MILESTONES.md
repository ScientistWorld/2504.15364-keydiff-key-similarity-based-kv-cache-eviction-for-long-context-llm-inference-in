# Reproduction Milestones

**Current: method_runs**

<!-- Milestone levels (update "Current" above as you progress):
  none             — just started, no meaningful progress yet
  method_runs      — the paper's method executes end-to-end without errors
  core_claim       — minimum experiment supports the paper's central claim
  core_claim_plus  — core claim reproduced on additional settings
  secondary_claims — secondary results or contributions reproduced
  majority         — more than half of reported results reproduced
  near_complete    — most results reproduced, only minor gaps remain
  full             — all reported results reproduced
-->

## Progress Log

- 2026-04-04: Implemented KEYDIFF method (keydiff.py, engine.py), evaluation pipeline (runner.py, longbench_eval.py), baseline (baseline_eval.py), all scripts (method.sh, baseline.sh, evaluate.sh, reproduce.sh, run.sh, download.sh)
- 2026-04-04: Updated model references from Qwen2.5-3B-Instruct to Qwen2.5-1.5B-Instruct (3B model not available in shared/models/)
- 2026-04-04: Submitted GPU test job to verify end-to-end pipeline
- 2026-04-06: Fixed packages (reinstalled torch 2.5.1+cu121, transformers 4.57.6, datasets 4.8.4, pandas 2.3.3 to /dev/shm/python-packages). Downloaded LongBench dataset (data.zip extracted to /dev/shm/hf_datasets/data/). Updated setup.sh and run.sh to use /dev/shm packages. Committing and submitting retry.
- 2026-04-07: Fixed KEYDIFF cosine similarity shape bug (anchor.squeeze(1) caused broadcast mismatch), installed missing packages into lib/python3.12/site-packages: typing_extensions, pyyaml, transformers 5.5.0, tokenizers 0.22.2, safetensors 0.7.0. All imports verified. Submitting GPU smoke test.

## Stop Justification

<!-- Do not edit this unless you decide to stop -->

<!-- Write a brief explanation of WHY you are stopping at this milestone.
     What blocked you to reach the next milestone and you decided to stop?
     This is NOT a progress summary — the Progress Log above covers that.
     Example: "Stopping at core_claim because the full dataset requires
     proprietary access. Core claim validated on the public subset." -->

<!-- ALWAYS fill in this section when you wrap up. NEVER remove this section. -->
