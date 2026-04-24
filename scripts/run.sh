#!/bin/bash
# GPU reproduction runner for the broader local KEYDIFF proxy.
#
# Rebuilds the main method scores from fresh method outputs, then refreshes the
# train/test split scorers from the same logs so the gym baseline stays aligned
# with the latest real reproduction pass.

set -e

cd /home/user

export MAX_EXAMPLES="${MAX_EXAMPLES:-8}"
export MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-512}"
export BLOCK_SIZE="${BLOCK_SIZE:-128}"

echo ""
echo "=== Reproduction ==="
bash /home/user/scripts/reproduce.sh

echo ""
echo "=== Train Slice ==="
bash /home/user/scripts/evaluate_train.sh

echo ""
echo "=== Test Slice ==="
bash /home/user/scripts/evaluate_test.sh

echo ""
echo "=== Split Validation ==="
python3 /home/user/scripts/validate_split_scores.py

echo ""
echo "Broader reproduction and split evaluation complete."
