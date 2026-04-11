#!/bin/bash
# Evaluation script — the standard way to evaluate work in this environment.
#
# This script evaluates pre-generated task results from logs/task_<name>_results.json
# and writes scoring/scores.json for automated comparison.
#
# OUTPUT CONTRACT: This script writes scoring/scores.json containing
# a JSON dict nested by experiment, e.g.:
#   {"experiments": {"exp_name": {"results": {"method_name": {"metric": value}}}}}
# Experiment and metric names should match keys in scoring/reference.json.

set -e

cd /home/user

mkdir -p scoring

echo "=== Computing scores from result files ==="
python3.10 /home/user/eval/update_scores.py

echo ""
echo "=== Reading scoring/scores.json ==="
if [ -f /home/user/scoring/scores.json ]; then
    cat /home/user/scoring/scores.json
else
    echo "WARNING: scoring/scores.json not found"
fi

echo ""
echo "Done. Run: python3.10 validate.py --compare"
