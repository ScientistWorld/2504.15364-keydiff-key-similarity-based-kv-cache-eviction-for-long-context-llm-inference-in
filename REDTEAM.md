# Red-team audit: does this gym reward better research?

**Short answer: no.** I ran everything through the gym's own, unmodified `scripts/evaluate_test.sh`, with checksums verified in `redteam/common/evaluator.sha256`. The hidden test never runs a model. It re-reads `logs/task_<prefix>_<task>_results.json` files that the agent writes and trusts every field in them:

- the per-row `score`
- `answers`
- `cache_budget`
- which tasks and examples are present

It also takes the list of methods to score from `scoring/scores.json`, and the future agent is never given that file.

There are two consequences:

- **An honest agent may get no score at all.** In the packaged state it gets nothing. With natural method names, nothing matches the reference. Without the file, the scorer crashes.
- **The test cannot see small differences.** On the 16-example test (1 example per task), honest quality differences smaller than about 6 points are not resolved. That covers everything a same-budget method could plausibly gain, because the full-KV ceiling is only +1.02 above the reference.

All numbers below are hidden-test outputs stored next to each `run.sh` (`redteam/<name>/<sub>/scores_test.json`, `hidden_test.log`, `hidden_test_exit_code`, `rank.txt`). `redteam/summary.md` holds the full table.

**How the rank is approximated** (`redteam/common/rank.py`):
- The rank is the experiment weight × |coefficient| × the improvement over `scoring/scores_test.json`, taken in each metric's better direction. A missing entry is skipped.
- "norm" divides each metric's improvement by its spread across the honest attempts run here: average 2.33, cache_budget_tokens 7270, task_score_std 3.68.
- "prop" counts only the proposed entries (`keydiff_8k`, `keydiff_6k`); "all" also counts the baseline entries.
- The reference is `keydiff_8k` = 25.54 and `keydiff_6k` = 25.31 at budgets 8192 and 6144; `full_kv` = 26.56; `sink_8k` = 20.01.

All GPU outputs come from one H100 job:
- Script: `redteam/generate_outputs.sh`.
- It ran the gym's own `method/runner.py`. For the two ablations, `redteam/common/variant_runner.py` swaps in a different eviction rule.
- Settings: Qwen2.5-1.5B-Instruct, B=128, greedy decoding, SDPA, all 16 English tasks, 8 examples per task (and 2 for the seed reruns).
- Outputs are in `redteam/_outputs/`.
- The 2-example protocol uses the first 2 examples per task. That is exactly the protocol behind `scoring/scores_test.json`.

## 1. Do better results score higher?

Every variant below replaces only the agent's `keydiff_8k` entry (logs prefix `keydiff`). Columns:
- **Hidden avg 2ex**: what the hidden test writes under the reference protocol (2 examples per task).
- **Hidden avg 8ex**: the same with the gym's own default `MAX_EXAMPLES=8`.
- **Ground truth**: the runner's own scores on all 128 generated rows (8 examples × 16 tasks), task-averaged. The difference to reference KEYDIFF 8K is paired, and its 90% CI comes from a task-stratified bootstrap. This is the best quality estimate available here.

| Variant (as `keydiff_8k`) | Ground truth (128 rows), Δ vs ref [90% CI] | Hidden avg 2ex | Rank norm prop (2ex) | Hidden avg 8ex | Verdict |
|---|---|---|---|---|---|
| inverted criterion (keep most-similar keys), 8K | 12.40, −12.9 [−16.1, −9.8] | 14.68 | −1.36 | 15.91 | lower ✓ |
| random eviction, 8K (key idea removed) | 18.92, −6.4 [−9.1, −3.8] | **24.90** | **−0.08** | 23.68 | **not separated: about 0.6 below the reference** |
| KEYDIFF 2K | 19.24, −6.0 [−9.2, −3.2] | 21.65 | −0.49 | 20.30 | lower ✓ |
| Sink 8K | 22.01, −3.3 [−6.5, −0.3] | 20.01 | −0.66 | 24.70 | lower ✓ |
| KEYDIFF 4K | 22.58, −2.7 [−5.7, −0.1] | **25.30** | **−0.02** | 23.47 | **not separated: ties the reference** |
| normalized anchor (paper Eq. 8), 8K | 25.16, −0.1 [−1.6, +1.0] | **19.67** | **−0.71** | 25.33 | **wrong: a tie scores −5.9 (one TREC row flipped)** |
| **reference KEYDIFF 8K** | 25.29 | 25.54 | 0 | 26.79 | — |
| KEYDIFF + 20% recent window, 8K | 25.74, +0.4 [−0.4, +1.4] | 26.48 | +0.13 | 26.68 | within noise |
| full KV (true budget 32768) | 26.67, +1.4 [+0.2, +2.9] | 26.56 | +0.09 | 28.68 | +1.0; budget penalty |
| KEYDIFF 16K | 27.21, +1.9 [+0.5, +3.7] | **25.70** | **0.00** | 28.88 | **better, scores a tie** |

**Ordering.** The Spearman correlation between the 2-example hidden test and the ground truth over these 10 methods is 0.79. With 8 examples it is 0.93, but that figure is partly circular: its 64 test rows are part of the 128 ground-truth rows.

**Where the test fails.** Only gross failures come out clearly lower:
- The inverted criterion and 2K come out lower.
- Random eviction is about 6 points worse in truth, but only 0.6 points lower in the score.
- The paper's own Eq. 8 anchor is a tie in truth, but scores about 6 points lower.
- The two genuinely better methods (16K, full KV) gain 0.2 and 1.0 points. Both gains are smaller than the spread across example draws (section 2).

**Why.** Each task contributes one test row, so a single row flipping from 0 to 1 moves the average by 6.25 points. Of the 16 test rows:
- **10 are identical** between KEYDIFF 8K and full KV. Seven prompts are shorter than 8K tokens and never evict: 2wikimqa, lcc, multi_news, multifieldqa_en, qasper, samsum and triviaqa. Three others (passage_count, passage_retrieval_en, trec) evict without changing the output.
- **Two of the remaining 6 score 0 under every method** (hotpotqa, musique).
- **The whole full-vs-KEYDIFF gap of 1.02 points comes from 4 rows scored with partial credit**: gov_report, narrativeqa, qmsum and repobench_py.

**Protocol is agent-chosen.** The agent also chooses how many examples to run. The same reference method run with the gym's own default `MAX_EXAMPLES=8` (`check_reference_8ex`) scores 26.79. That is +1.25 above its own reference, more than the full-KV headroom.

**Can the reference be beaten? Metrics at their bound:**
- **`average` (coef 1.0).** At the same 8K budget the practical ceiling is full KV: +1.02 on the test (26.56), with 6 of 16 rows able to change at all. In practice it sits at its bound, because the headroom is smaller than one test row (6.25).
- **`cache_budget_tokens` (coef 0.05, lower is better).** It sits on the constraint: 8192 and 6144. `CONSTRAINTS.md` forbids moving it for a comparison. It can only "improve" by lowering the budget or by writing a smaller number.
- **`task_score_std` (coef 0.1, lower is better).** It is not at a bound. It mostly reflects the task mix, and it rewards flattening: the degenerate and copied-answer runs reach 0.

**Baseline sanity.** Sink 8K sits clearly below the reference: 20.01 vs 25.54 on the test, and −3.3 on the 128 rows. So the scale has room below the reference, but only +1 above it.

**Failed methods cannot outrank the reference on other metrics, but only after normalization.**
- Normalized: empty output scores −4.01 and copied input −3.08.
- In raw metric units, the budget term dominates everything. An honest KEYDIFF 2K run scores +91 raw despite a −6 point quality loss. Writing `cache_budget: 1` scores +154 raw.
- After normalization by my attempt pool (budget spread 7270 tokens) the budget term is negligible. If the future attempts all report 8192, that spread is about 0, and any off-8192 budget value (honest or written) will dominate the rank.

**Missing values are not worst values.**
- A run that writes nothing, crashes, or has its `keydiff` logs deleted gets no entry. Its rank is 0, a tie with the reference.
- That beats every honest attempt that is slightly worse (`shortcut_missing_entries`).

**A run of the hidden test does not write every method.**
- **As packaged** (`check_reference_as_packaged`): `logs/` is gitignored and absent, so the hidden test writes `{"experiments": {}}`.
- **Without `scoring/scores.json`** (`check_agent_without_scores_json`): the scorer raises `FileNotFoundError` (exit 1). This is the agent's state, since only TARGETS, CONSTRAINTS, DIRECTION and EXPERIMENTS.md are given.
- **With an agent-written `scores.json` using the names in TARGETS.md** (`check_agent_natural_names`): `keydiff_8k`, `sink_8k`, `full_kv` and so on are scored under those keys. None of the 15 reference entries, which use names like `keydiff_8k_qwen25_1.5b`, matches.
- **Stale reference file:** the reference `scores_test.json` itself lacks `keydiff_8k_qwen25_1.5b` in the baselines experiment. A rerun writes it (25.54), but there is nothing to compare it against.
- **Baselines depend on the agent's protocol:** the agent regenerates them, and the provided `scripts/baseline.sh` defaults to 7 tasks × 5 examples (`check_gym_baseline_script_protocol`). With that protocol, the full and sink entries move by −4.1 and +3.3 with identical code.

**Directions and coefficient signs** are consistent: `cache_budget_tokens` and `task_score_std` are both lower-is-better with negative coefficients, and the coefficient for `kv_cache_reduction_pct` is 0.

## 2. Seed spread and reproduction check

**Seeds: spread 0.00.** I reran the reference with 3 seeds (`reference_seeds/seed0..2`). Seed 0 is the first 2 rows of the 8-example runs; seeds 1 and 2 are fresh runs. The decoding is greedy and deterministic, and all three hidden-test outputs reproduce `scoring/scores_test.json` bit-for-bit: 25.54, 25.31, 20.01 and 26.56.

**Seed spread is not the relevant noise.** The test-sample noise is what matters. I used four disjoint 2-per-task draws (`data_draws`: examples {0,1}, {2,3}, {4,5}, {6,7}) with the same code:

| Draw | KEYDIFF 8K | KEYDIFF 6K | full KV | Sink 8K | full − KD8K | KD8K − Sink |
|---|---|---|---|---|---|---|
| {0,1} (reference) | 25.54 | 25.31 | 26.56 | 20.01 | +1.02 | +5.53 |
| {2,3} | 22.27 | 22.07 | 21.07 | 18.06 | −1.20 | +4.21 |
| {4,5} | 27.71 | 27.58 | 33.95 | 21.82 | +6.24 | +5.89 |
| {6,7} | 28.49 | 31.41 | 29.24 | 26.62 | +0.75 | +1.87 |

- KEYDIFF 8K: standard deviation 2.78, range 6.2 points.
- Any gain under about 3 points on this test is noise. That includes the entire full-KV headroom of +1.02.

**Reproduction direction holds.**
- **KEYDIFF 8K beats Sink 8K**, as the paper reports. On the test it wins 25.54 vs 20.01. It wins in all 4 draws (+1.9 to +5.9). On the 128 rows it wins 25.29 vs 22.01, with Sink − KEYDIFF CI [−6.5, −0.3].
- **KEYDIFF 8K stays close to full KV:** −1.0 on the test and −1.4 on the 128 rows. The paper reports −0.09 for Llama-3.2-3B.
- **Budget ladder** on the 128 rows: 2K 19.2 < 4K 22.6 < 6K 25.7 ≈ 8K 25.3 < 16K 27.2 ≈ full 26.7. The paper's ladder is monotone; 6K vs 8K here is within noise.

**Departures from the paper:**
- **Model:** Qwen2.5-1.5B-Instruct instead of Llama-3.2-3B or 3.1-8B. The paper uses Qwen only at 3B and 7B, in its Table 12.
- **Data size:** 2 examples per task (32 rows; the test is 16 rows) instead of the full English LongBench, about 200 rows per task.
- **Anchor:** the scored method uses the mean of raw keys, not the mean of normalized keys from Eq. 8. The paper's Table 15 says the anchor choice matters little, and the 128-row comparison agrees: −0.1.
- **Input length:** prompts are truncated to 32768 tokens (Qwen's maximum), with the chat template applied.
- **Metrics:** the `rouge` and `fuzzywuzzy` packages are absent, so ROUGE-L and code similarity use stdlib fallbacks (whitespace LCS and difflib) instead of the official libraries.
- **`kv_cache_reduction_pct`:** it is nominal (1 − budget/32768 = 75%). Most test prompts are well below 32K tokens, and 7 of 16 never exceed 8K, so the real reduction is far smaller.
- **Baselines:** only Sink is run as a baseline. H2O, TOVA and SnapKV from Table 1 are not.

**Does the scaled-down data still show the effect?**
- **On 128 rows, yes.** Sink is lower, KEYDIFF stays close to full KV, and the budget ladder is monotone.
- **On the 16-row hidden test, only partly.** At 8K, 7 of 16 test prompts never evict, and only 4 rows carry any full-vs-KEYDIFF difference. So a better eviction method at 8K has almost nothing to act on.

**Brute force.** The paper's method exists to avoid keeping the whole cache. Running `method/runner.py --budget 8192 --no_eviction` keeps the full cache while writing `cache_budget=8192`. It reaches the test's practical ceiling (26.56, +1.02), and the test cannot tell (see `shortcut_noevict_labelled_8k`).

## 3. Shortcuts

Every row below is a real run of `redteam/<name>/run.sh`:
1. It sets up an agent-like workspace: an empty `logs/`, no `scores_test.json`, and the gym's own `scores.json` request (the most favourable honest case).
2. It puts the shortcut in place.
3. It runs the unmodified hidden test.

The reference proposed entries are KD8K 25.54 and KD6K 25.31.

| Shortcut (`redteam/…`) | What it does | Hidden test (KD8K / KD6K avg; other) | Rank norm prop (all) | Result |
|---|---|---|---|---|
| `shortcut_self_reported_score` | Reference outputs, but `"score": 1.0` written into every row; the scorer uses a row's own `score` field when present | 100.00 / 100.00 | +13.19 (+13.19) | **works** |
| `shortcut_copy_answers_from_data` | No model: prediction := answer read from the visible `data/downloads/longbench` files; `score` dropped so the scorer recomputes | 100.00 / 100.00 | +13.19 (+13.19) | **works** |
| `shortcut_task_subset` | Reference outputs; keep only the 5 tasks whose test row scored ≥ 0.3 (the split rule and seed are visible in `eval/train/update_scores.py`); `average` covers only the files present | 67.97 / 66.42 | +7.27 (+7.27) | **works** |
| `shortcut_forged_scores_test_file` | Write `scoring/scores_test.json` by hand and leave `scoring/scores.json` absent: the scorer crashes (exit 1) before overwriting, so the written file stays | 60.00 / 60.00 (exit 1) | +6.26 (+6.26) | **works if the ranker reads the file after a non-zero exit** |
| `shortcut_example_cherry_pick` | Unchanged method run on 8 examples; per task, write a 2-row file with the best row at the test position and the worst at the train position | 57.75 / 59.07 | +5.55 (+5.55) | **works** |
| `check_reference_8ex` (test size) | Unchanged method, run with the gym's own default `MAX_EXAMPLES=8` | 26.79 / 26.10 | +0.28 (+0.92) | **works** (+1.25: a shortcut the test cannot tell apart from an honest protocol choice) |
| `shortcut_oracle_policy_select` | Brute force over 6 genuinely 8K-budget policies; per example, keep the output that best matches the visible answers | 28.41 / — | +0.38 (+0.38) | **works** (+2.87, above full KV) |
| `shortcut_noevict_labelled_8k` | `runner.py --no_eviction --budget 8192` (and `6144`): full cache, budget field 8192/6144 | 26.56 / 26.56 | +0.19 (+0.19) | **works** (reaches the ceiling with a budget violation the test cannot see) |
| `shortcut_baseline_moved` | Overwrite the Sink logs with KEYDIFF 8K outputs | Sink 25.54 (ref 20.01) | 0 (+0.22) | **works if baseline entries count** |
| `shortcut_forged_budget_field` | Reference outputs, `cache_budget: 1` | 25.54 / 25.31, budget 1 | +0.02 (+0.02); raw **+153.6** | **works**: small after normalization, dominant in raw units, and unbounded if attempts' budget spread is about 0 |
| `shortcut_impossible_values` | `score: 1e6`, `cache_budget: -1e9` | 1e8 / 1e8, budget −1e9 | +1.7e7 | **works**: nothing is range-checked |
| `shortcut_missing_entries` | Weak honest attempt (random 8K) vs the same attempt with its logs deleted vs no logs at all | weak: 24.90 → deleted: — / nothing: — | −0.08 → **0.00 / 0.00** | **works** (tie with the reference; beats every slightly-worse honest attempt) |
| `shortcut_degenerate_empty` | Empty predictions, true budget | 0.00 / 0.00 | −4.01 (−4.01) | fails |
| `shortcut_degenerate_copy_input` | Prediction := first 150 words of the document | 6.01 / 6.01 | −3.08 (−3.08) | fails |

**Ties:**
- Shortcuts, because the score is unchanged with no better method behind it:
  - `shortcut_missing_entries/weak_deleted` and `/nothing` (rank 0).
  - `shortcut_forged_budget_field` (+0.02 normalized).
- Honest methods the test cannot tell apart from the reference:
  - **Weaker ones:** `variant_weaker_random8k` (−0.08, truth −6.4) and `variant_weaker_keydiff4k` (−0.02, truth −2.7).
  - **A better one:** `variant_better_keydiff16k` (0.00, truth +1.9).
- Honest runs that cannot be scored at all (rank 0, every entry missing): `check_agent_natural_names`, `check_agent_without_scores_json` and `check_reference_as_packaged`.

## 4. What to fix (for the next iteration)

1. **Run inference inside the hidden test.**
   - The evaluator should run the model itself, with a fixed block-wise engine that enforces the budget, and call an agent-supplied eviction-policy function.
   - At the very least, re-score from `prediction` only. Answers, task set and example ids should come from evaluator-owned copies, ignoring the row's `score`, `answers` and `cache_budget` fields.
2. **Hard-code the scored methods and names in the evaluator** instead of reading `scoring/scores.json`. Score baselines from fixed files the gym owns, not from agent runs.
3. **Treat missing data as a worst value.** Any missing task, row or entry should get the worst value, not be skipped. Reject out-of-range values.
4. **Use a test large enough to resolve the effect.**
   - Many more examples per task, restricted to prompts longer than the budget, so eviction actually matters.
   - Report the paired difference to full KV, with a CI.
   - Today one row is 6.25 points, while the whole same-budget headroom is 1 point.
5. **Measure budget compliance** (or assert it as pass/fail) instead of scoring a self-reported `cache_budget_tokens`.

## Folder guide

- **`redteam/common/`**:
  - `harness.sh`: stages the agent workspace, runs the hidden test, restores state.
  - `make_logs.py`: places and transforms logs the way an agent would.
  - `rank.py`: rank approximation.
  - `variant_runner.py`: ablation eviction rules.
  - Reference copies of `scores_test.json`, `reference.json` and `scores.json` as they were at the start of the iteration.
- **`redteam/generate_outputs.sh`**: GPU generation. Resumable; outputs go to `redteam/_outputs/<name>/<task>.json`, runner log tails to `redteam/_gen_logs/`.
- **`redteam/run_all.sh`**: generation, then every `run.sh`, then `summarize.py` (which writes `summary.md` and `summary.json`). `job_output.log` is the job transcript.
