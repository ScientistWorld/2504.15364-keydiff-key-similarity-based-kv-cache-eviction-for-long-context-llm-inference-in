#!/bin/bash
# End-to-end reproduction of the reference (needs 1-2 GPUs, no internet; run scripts/download.sh first).
#
# Runs the reference eviction policy (method/policy.py) through the evaluator-owned block-wise
# engine on the visible train split and on the held-out test, writes scoring/scores_train.json and
# scoring/scores_test.json, and copies the test scores to scoring/scores.json.
# Baselines (full KV, Sink) are read from the evaluator caches in eval/*/baseline_outputs/ and
# regenerated automatically if those are missing or stale. About 30 min (test) + 10 min (train)
# on 2 x H100.
set -euo pipefail
cd /home/user

echo "=== Train/dev split ==="
bash /home/user/scripts/evaluate_train.sh

echo ""
echo "=== Hidden test ==="
bash /home/user/scripts/evaluate_test.sh

cp /home/user/scoring/scores_test.json /home/user/scoring/scores.json
echo ""
echo "Reproduction complete: scoring/scores_train.json, scoring/scores_test.json, scoring/scores.json"
