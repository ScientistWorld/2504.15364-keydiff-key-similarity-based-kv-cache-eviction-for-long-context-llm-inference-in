#!/bin/bash
# Evaluation script for the visible train slice.
#
# Mirrors scripts/evaluate.sh: reads pre-generated task results from
# logs/task_<name>_results.json and writes scoring/scores_train.json.

set -e

cd /home/user

mkdir -p scoring

echo "=== Computing train-slice scores from result files ==="
python3.12 /home/user/eval/train/update_scores.py

echo ""
echo "=== Reading scoring/scores_train.json ==="
if [ -f /home/user/scoring/scores_train.json ]; then
    cat /home/user/scoring/scores_train.json
else
    echo "WARNING: scoring/scores_train.json not found"
fi

echo ""
echo "Done. Run: python3.12 validate.py --compare"
