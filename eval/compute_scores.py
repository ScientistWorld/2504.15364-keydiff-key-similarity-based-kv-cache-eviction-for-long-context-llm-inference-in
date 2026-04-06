#!/usr/bin/env python3
"""
Compute evaluation scores from result files and write to scoring/scores.json.

Reads result files from /home/user/logs/ and produces scoring/scores.json
in the same structure as scoring/reference.json.
"""

import json
import os
import glob
from collections import defaultdict


def compute_average_from_files(pattern: str) -> float:
    """Compute average score from all result files matching pattern."""
    files = glob.glob(pattern)
    if not files:
        return 0.0

    all_scores = []
    for fpath in files:
        with open(fpath) as f:
            results = json.load(f)
        if isinstance(results, list):
            scores = [r.get("score", r.get("correct", 0.0)) for r in results]
        elif isinstance(results, dict) and "score" in results:
            scores = [results["score"]]
        else:
            continue
        all_scores.extend(scores)

    return sum(all_scores) / len(all_scores) if all_scores else 0.0


def compute_task_scores_from_files(pattern: str) -> dict:
    """Compute per-task average scores."""
    files = glob.glob(pattern)
    task_scores = {}
    for fpath in files:
        fname = os.path.basename(fpath)
        # Extract task name: task_keydiff_<name>_results.json or task_baseline_<name>_results.json
        if fname.startswith("task_keydiff_"):
            task_name = fname.replace("task_keydiff_", "").replace("_results.json", "")
            prefix = "keydiff"
        elif fname.startswith("task_baseline_"):
            task_name = fname.replace("task_baseline_", "").replace("_results.json", "")
            prefix = "baseline"
        else:
            continue

        with open(fpath) as f:
            results = json.load(f)

        if isinstance(results, list):
            scores = [r.get("score", r.get("correct", 0.0)) for r in results]
        else:
            scores = [results.get("score", 0.0)]

        avg = sum(scores) / len(scores) if scores else 0.0
        key = f"{prefix}_{task_name}"
        task_scores[key] = avg

    return task_scores


def main():
    os.makedirs("/home/user/scoring", exist_ok=True)

    # Compute scores for synthetic token preservation experiment
    keydiff_scores = compute_task_scores_from_files("/home/user/logs/task_keydiff_*_results.json")
    baseline_scores = compute_task_scores_from_files("/home/user/logs/task_baseline_*_results.json")

    # Compute overall averages
    all_keydiff = list(keydiff_scores.values())
    all_baseline = list(baseline_scores.values())

    keydiff_avg = sum(all_keydiff) / len(all_keydiff) if all_keydiff else 0.0
    baseline_avg = sum(all_baseline) / len(all_baseline) if all_baseline else 0.0

    # Build scores.json
    scores = {
        "experiments": {
            "synthetic_token_preservation": {
                "results": {}
            }
        }
    }

    if baseline_avg > 0:
        scores["experiments"]["synthetic_token_preservation"]["results"]["full_no_eviction"] = {
            "average": round(baseline_avg, 4)
        }

    if keydiff_avg > 0:
        # Determine budget from task name if available
        budget_tag = "8k"  # default
        scores["experiments"]["synthetic_token_preservation"]["results"]["keydiff_8k"] = {
            "average": round(keydiff_avg, 4)
        }

    # Also add per-task breakdown
    for key, val in keydiff_scores.items():
        task = key.replace("keydiff_", "")
        scores["experiments"]["synthetic_token_preservation"]["results"][f"keydiff_8k_{task}"] = {
            "average": round(val, 4)
        }

    for key, val in baseline_scores.items():
        task = key.replace("baseline_", "")
        scores["experiments"]["synthetic_token_preservation"]["results"][f"full_no_eviction_{task}"] = {
            "average": round(val, 4)
        }

    # Save scores
    with open("/home/user/scoring/scores.json", "w") as f:
        json.dump(scores, f, indent=2)

    print("Scores written to /home/user/scoring/scores.json")
    print(f"  KEYDIFF average: {keydiff_avg:.4f}")
    print(f"  Baseline (no eviction) average: {baseline_avg:.4f}")
    print(f"  Gap: {keydiff_avg - baseline_avg:.4f}")
    print()
    print("Per-task breakdown:")
    all_tasks = sorted(set(k.replace("keydiff_", "").replace("baseline_", "") for k in list(keydiff_scores.keys()) + list(baseline_scores.keys())))
    for task in all_tasks:
        kd = keydiff_scores.get(f"keydiff_{task}", 0)
        bl = baseline_scores.get(f"baseline_{task}", 0)
        print(f"  {task}: KEYDIFF={kd:.4f}, Full={bl:.4f}, Gap={kd-bl:.4f}")


if __name__ == "__main__":
    main()
