#!/bin/bash
# CPU evaluation job for the visible train slice and held-out test slice.
#
# This job re-scores the pre-generated LongBench result files and validates the
# resulting train/test score artifacts.

set -e

cd /home/user

echo "=== Train Slice ==="
bash /home/user/scripts/evaluate_train.sh

echo ""
echo "=== Test Slice ==="
bash /home/user/scripts/evaluate_test.sh

echo ""
echo "=== Validation ==="
python3 /home/user/validate.py --compare --post-design

echo ""
echo "CPU evaluation complete."
