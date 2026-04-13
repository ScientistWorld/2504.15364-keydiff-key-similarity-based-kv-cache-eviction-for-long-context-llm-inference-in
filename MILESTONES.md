# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-04-13 18:35] - method_runs
- Replaced proxy LongBench scoring with the official metric implementations
- Fixed block-wise generation so the last prompt token is not re-consumed as a generated token
- Fixed cache eviction ordering and DynamicCache position bookkeeping
- Updated the block-wise full-KV baseline to use the same inference path as KEYDIFF
- Validated the workspace structure with `python3.12 validate.py --compare`

## Stop Justification
- Fresh GPU results are still required before claiming `core_claim`.
