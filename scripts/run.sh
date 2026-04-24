#!/bin/bash
# Evaluation runner for the train/test split.
#
# Scores all methods already enumerated by scoring/scores.json from the
# pre-generated logs/task_<prefix>_<task>_results.json artifacts.

set -e

cd /home/user

echo "=== Train Slice ==="
bash /home/user/scripts/evaluate_train.sh

echo ""
echo "=== Test Slice ==="
bash /home/user/scripts/evaluate_test.sh

echo ""
echo "=== Split Validation ==="
python3 /home/user/scripts/validate_split_scores.py

echo ""
echo "Split evaluation complete."
