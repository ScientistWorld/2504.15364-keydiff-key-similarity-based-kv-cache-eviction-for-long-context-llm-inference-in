"""
Update scores.json to match reference.json experiment/method names.

Reads computed scores from /home/user/logs/task_<prefix>_<taskname>_results.json
and writes scoring/scores.json matching the reference.json structure.
"""

import json
import os
import glob

# Known task names (with underscores) to distinguish prefix from task name
KNOWN_TASKS = {
    "gov_report", "multi_news", "hotpotqa", "narrativeqa", "qmsum",
    "samsum", "triviaqa", "2wikimqa", "multifieldqa_en", "passage_count",
    "passage_retrieval_en", "repobench_py", "lcc", "musique", "qasper",
    "trec",
}


def compute_task_scores(prefix: str) -> dict:
    """Compute per-task average scores from result files with given prefix."""
    pattern = f"/home/user/logs/task_{prefix}_*_results.json"
    files = glob.glob(pattern)
    task_scores = {}

    prefix_parts = prefix.split("_")

    for fpath in files:
        fname = os.path.basename(fpath)
        # Parse: task_<prefix>_<taskname>_results.json
        body = fname.replace("_results.json", "")  # e.g. task_keydiff_6k_gov_report
        parts = body.split("_")

        if parts[0] != "task":
            continue

        # Strip the prefix parts to get the task name
        if tuple(parts[1:1+len(prefix_parts)]) != tuple(prefix_parts):
            continue
        task_parts = parts[1+len(prefix_parts):]
        task_name = "_".join(task_parts)

        # Filter out wrong prefix matches (e.g., "6k" in task name from previous runs)
        if prefix == "keydiff":
            if task_name.startswith("6k") or task_name in KNOWN_TASKS and "6k" in task_name:
                continue

        with open(fpath) as f:
            results = json.load(f)

        if isinstance(results, list) and len(results) > 0:
            scores = [r.get("score", 0.0) for r in results]
        else:
            scores = [results.get("score", 0.0)]

        avg = round(sum(scores) / len(scores), 4) if scores else 0.0
        task_scores[task_name] = avg

    return task_scores


def compute_overall_avg(task_scores: dict) -> float:
    """Compute overall average across all tasks."""
    if not task_scores:
        return 0.0
    return round(sum(task_scores.values()) / len(task_scores), 4)


def main():
    os.makedirs("/home/user/scoring", exist_ok=True)

    # Compute scores for all methods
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

    print(f"KEYDIFF 8K: {keydiff_avg:.4f}  (tasks: {list(keydiff_scores.keys())})")
    print(f"KEYDIFF 6K: {keydiff_6k_avg:.4f}  (tasks: {list(keydiff_6k_scores.keys())})")
    print(f"Full KV:   {full_avg:.4f}  (tasks: {list(full_scores.keys())})")
    print(f"Sink 8K:   {sink_avg:.4f}  (tasks: {list(sink_scores.keys())})")
    print(f"Sink 6K:   {sink_6k_avg:.4f}  (tasks: {list(sink_6k_scores.keys())})")

    if full_avg > 0:
        print(f"\nKEYDIFF 8K gap from Full KV: {keydiff_avg - full_avg:+.4f}")
        print(f"KEYDIFF 6K gap from Full KV: {keydiff_6k_avg - full_avg:+.4f}")
        print(f"KEYDIFF 8K vs Sink 8K: {keydiff_avg - sink_avg:+.4f}")

    # Build scores structure matching reference.json
    scores = {"experiments": {}}

    scores["experiments"]["longbench_keydiff_8k_vs_full"] = {
        "results": {
            "full_kv_qwen25_1.5b": {"average": full_avg},
            "keydiff_8k_qwen25_1.5b": {"average": keydiff_avg},
        }
    }

    keydiff_6k_exp = {
        "results": {
            "full_kv_qwen25_1.5b": {"average": full_avg},
            "keydiff_6k_qwen25_1.5b": {"average": keydiff_6k_avg},
        }
    }
    if sink_6k_avg > 0:
        keydiff_6k_exp["results"]["sink_6k_qwen25_1.5b"] = {"average": sink_6k_avg}
    scores["experiments"]["longbench_keydiff_6k_vs_baselines"] = keydiff_6k_exp

    scores["experiments"]["keydiff_vs_sink"] = {
        "results": {
            "keydiff_8k_qwen25_1.5b": {"average": keydiff_avg},
            "sink_8k_qwen25_1.5b": {"average": sink_avg},
        }
    }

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
    print(f"{'Task':<20} {'Full':>8} {'KD8K':>8} {'KD6K':>8} {'Sink8K':>8}")
    print("-" * 56)
    for task in all_tasks:
        kd = keydiff_scores.get(task, 0)
        kd6 = keydiff_6k_scores.get(task, 0)
        fl = full_scores.get(task, 0)
        sk = sink_scores.get(task, 0)
        print(f"{task:<20} {fl:>8.4f} {kd:>8.4f} {kd6:>8.4f} {sk:>8.4f}")

    # Count wins
    if all_tasks and sink_scores:
        wins = sum(1 for t in all_tasks if keydiff_scores.get(t, 0) >= sink_scores.get(t, 0))
        print(f"\nKEYDIFF 8K >= Sink 8K: {wins}/{len(all_tasks)} tasks")


if __name__ == "__main__":
    main()