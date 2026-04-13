"""
Update scores.json to match reference.json experiment/method names.

Reads computed scores from /home/user/logs/task_<prefix>_<taskname>_results.json
and writes scoring/scores.json matching the reference.json structure.

Method prefix mapping:
  keydiff     -> keydiff_8k (KEYDIFF at 8K budget)
  keydiff_6k  -> keydiff_6k (KEYDIFF at 6K budget)
  full        -> full_kv (Full KV baseline, no eviction)
  sink        -> sink_8k (Sink attention at 8K budget)
  sink_6k     -> sink_6k (Sink attention at 6K budget)

Scores are computed from raw result files as proper percentage averages.
"""

import json
import os
import glob


def compute_task_scores(prefix: str) -> dict:
    """Compute per-task average scores from result files with given prefix."""
    pattern = f"/home/user/logs/task_{prefix}_*_results.json"
    files = glob.glob(pattern)
    task_scores = {}

    for fpath in files:
        fname = os.path.basename(fpath)
        # Parse: task_<prefix>_<taskname>_results.json
        # Handle multi-token prefixes like "keydiff_6k" -> ['task', 'keydiff', '6k', 'hotpotqa']
        parts = fname.replace("_results.json", "").split("_")
        if len(parts) >= 3 and parts[0] == "task":
            # Build prefix from parts[1], joining underscore-separated tokens
            # until we match or run out of parts
            prefix_parts = prefix.split("_")
            matched_parts = parts[1:1+len(prefix_parts)]
            if matched_parts != prefix_parts:
                continue
            task_name = "_".join(parts[1+len(prefix_parts):])
        else:
            continue

        # Filter out 6K tasks from 8K prefix
        if prefix == "keydiff" and task_name.startswith("6k"):
            continue
        # For keydiff_6k prefix, task_name is already the plain task name
        # (e.g. 'hotpotqa') since prefix=['keydiff','6k'] consumes 2 parts

        with open(fpath) as f:
            results = json.load(f)

        if isinstance(results, list) and len(results) > 0:
            scores = [r.get("score", r.get("correct", 0.0)) for r in results]
        else:
            scores = [results.get("score", 0.0)]

        avg = round(sum(scores) / len(scores), 4) if scores else 0.0
        task_scores[task_name] = avg

    return task_scores


def compute_overall_avg(task_scores: dict) -> float:
    """Compute overall average across all tasks (0-100 scale)."""
    if not task_scores:
        return 0.0
    return round(sum(task_scores.values()) / len(task_scores), 4)


def main():
    os.makedirs("/home/user/scoring", exist_ok=True)

    # Compute scores for different methods
    keydiff_scores = compute_task_scores("keydiff")
    keydiff_6k_scores = compute_task_scores("keydiff_6k")
    full_scores = compute_task_scores("full")
    sink_scores = compute_task_scores("sink")
    sink_6k_scores = compute_task_scores("sink_6k")

    # Compute overall averages
    keydiff_avg = compute_overall_avg(keydiff_scores)
    keydiff_6k_avg = compute_overall_avg(keydiff_6k_scores)
    full_avg = compute_overall_avg(full_scores)
    sink_avg = compute_overall_avg(sink_scores)
    sink_6k_avg = compute_overall_avg(sink_6k_scores)

    print(f"KEYDIFF 8K: {keydiff_avg:.4f}")
    print(f"KEYDIFF 6K: {keydiff_6k_avg:.4f}")
    print(f"Full KV:   {full_avg:.4f}")
    print(f"Sink 8K:   {sink_avg:.4f}")
    print(f"Sink 6K:   {sink_6k_avg:.4f}")

    if full_avg > 0:
        gap_8k = keydiff_avg - full_avg
        gap_6k = keydiff_6k_avg - full_avg
        print(f"\nKEYDIFF 8K gap from Full KV: {gap_8k:+.4f}")
        print(f"KEYDIFF 6K gap from Full KV: {gap_6k:+.4f}")
        print(f"KEYDIFF vs Sink 8K: {keydiff_avg - sink_avg:+.4f}")

    # Build scores structure matching reference.json experiment names
    scores = {"experiments": {}}

    # ===== Experiment 1: KEYDIFF 8K vs Full KV (core claim) =====
    scores["experiments"]["longbench_keydiff_8k_vs_full"] = {
        "results": {
            "full_kv_qwen25_1.5b": {"average": full_avg},
            "keydiff_8k_qwen25_1.5b": {"average": keydiff_avg},
        }
    }

    # ===== Experiment 2: KEYDIFF 6K vs baselines =====
    scores["experiments"]["longbench_keydiff_6k_vs_baselines"] = {
        "results": {
            "full_kv_qwen25_1.5b": {"average": full_avg},
            "keydiff_6k_qwen25_1.5b": {"average": keydiff_6k_avg},
            "sink_6k_qwen25_1.5b": {"average": sink_6k_avg},
        }
    }

    # ===== Experiment 3: KEYDIFF 8K vs Sink =====
    scores["experiments"]["keydiff_vs_sink"] = {
        "results": {
            "keydiff_8k_qwen25_1.5b": {"average": keydiff_avg},
            "sink_8k_qwen25_1.5b": {"average": sink_avg},
        }
    }

    # Save scores
    with open("/home/user/scoring/scores.json", "w") as f:
        json.dump(scores, f, indent=2)

    print("\nScores written to /home/user/scoring/scores.json")

    # Per-task breakdown
    all_tasks = sorted(set(
        list(keydiff_scores.keys()) +
        list(keydiff_6k_scores.keys()) +
        list(full_scores.keys()) +
        list(sink_scores.keys())
    ))
    print("\nPer-task breakdown:")
    for task in all_tasks:
        kd = keydiff_scores.get(task, 0)
        kd6 = keydiff_6k_scores.get(task, 0)
        fl = full_scores.get(task, 0)
        sk = sink_scores.get(task, 0)
        print(f"  {task}: Full={fl:.4f}, KEYDIFF_8K={kd:.4f}, KEYDIFF_6K={kd6:.4f}, Sink_8K={sk:.4f}")


if __name__ == "__main__":
    main()