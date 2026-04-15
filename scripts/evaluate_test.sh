#!/bin/bash
# Evaluation script for the held-out test slice.
#
# Mirrors scripts/evaluate.sh: reads pre-generated task results from
# logs/task_<name>_results.json and writes scoring/scores_test.json.

set -e

cd /home/user

mkdir -p scoring

echo "=== Computing test-slice scores from result files ==="
python3.12 /home/user/eval/test/update_scores.py

echo ""
echo "=== Reading scoring/scores_test.json ==="
if [ -f /home/user/scoring/scores_test.json ]; then
    cat /home/user/scoring/scores_test.json
else
    echo "WARNING: scoring/scores_test.json not found"
fi

echo ""
echo "Done. Run: python3.12 validate.py --compare"
