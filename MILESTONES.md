# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-04-13 19:05] - method_runs
- Completed the first honest long-context GPU run after fixing the prompt protocol
- Verified that the full-KV baseline now handles 31K-token prompts and produces coherent outputs
- Observed that KEYDIFF 8K still collapses badly under eviction, so `core_claim` is not yet justified
- Fixed a likely method mismatch: KEYDIFF now evicts whole token positions shared across KV heads instead of selecting positions independently per head

### [2026-04-13 19:20] - method_runs
- Reviewed the next GPU run and confirmed the shared-token-position / normalized-anchor KEYDIFF variant degraded even further
- Determined from the paper text that LongBench uses the efficient KEYDIFF variant with unnormalized keys in subsequent experiments
- Updated the implementation to make KEYDIFF variants explicit and restored the paper-closer raw-anchor, per-KV-head selection as the default for the next submission

### [2026-04-13 18:55] - method_runs
- Audited the carried-over workspace and confirmed the implementation is real KEYDIFF, not a surrogate
- Found that the previous "full KV" evaluation hard-capped prompts at 8K, invalidating the comparison on long contexts
- Fixed the runner to use official LongBench prompts, first-half/last-half truncation, chat templating, and task-specific generation limits
- Re-targeted `scripts/run.sh` to a focused long-context core-claim subset before the next GPU submission

### [2026-04-13 18:35] - method_runs
- Replaced proxy LongBench scoring with the official metric implementations
- Fixed block-wise generation so the last prompt token is not re-consumed as a generated token
- Fixed cache eviction ordering and DynamicCache position bookkeeping
- Updated the block-wise full-KV baseline to use the same inference path as KEYDIFF
- Validated the workspace structure with `python3.12 validate.py --compare`

## Stop Justification
- Fresh GPU results are still required before claiming `core_claim`; the last available scores were produced with an invalid prompt/evaluation protocol.
