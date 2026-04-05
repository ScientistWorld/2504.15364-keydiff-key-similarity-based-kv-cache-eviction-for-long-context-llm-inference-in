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

# Default: read results from logs/scores.json (summary file from runner)
RESULTS_FILE="${1:-/home/user/logs/scores.json}"

if [ ! -f "$RESULTS_FILE" ]; then
    echo "Error: Results file not found: $RESULTS_FILE"
    echo "Please run the method first (bash scripts/method.sh)"
    exit 1
fi

echo "Reading results from: $RESULTS_FILE"
cat "$RESULTS_FILE"

# Build scores.json in the reference format
python3 << 'PYEOF'
import json
import os

# Read the summary scores file
scores_file = "/home/user/logs/scores.json"
if not os.path.exists(scores_file):
    print("Error: /home/user/logs/scores.json not found")
    exit(1)

with open(scores_file) as f:
    task_scores = json.load(f)

# Build scores.json matching reference.json structure
# We report on the qwen25_1.5b_longbench_b128 experiment
avg_score = task_scores.get("average", 0.0)

# Extract per-task scores
per_task = {}
for task, score in task_scores.items():
    if task != "average":
        per_task[task] = score

scores = {
    "experiments": {
        "qwen25_1.5b_longbench_b128": {
            "results": {
                "keydiff_8k": {
                    "average": avg_score
                }
            }
        }
    }
}

# Add per-task scores
for task, score in per_task.items():
    # Map to expected task names in reference.json
    task_key = task.replace("_en", "_en")  # already in expected format
    scores["experiments"]["qwen25_1.5b_longbench_b128"]["results"]["keydiff_8k"][task] = score

with open("/home/user/scoring/scores.json", "w") as f:
    json.dump(scores, f, indent=2)

print(f"\nScores written to /home/user/scoring/scores.json")
print(f"  Average: {avg_score:.4f}")
PYEOF

echo ""
echo "Done. Run: python3 validate.py --compare"
