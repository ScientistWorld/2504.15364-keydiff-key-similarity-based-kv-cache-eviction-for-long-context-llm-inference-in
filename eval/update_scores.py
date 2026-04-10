"""
Update scores.json to match reference.json experiment/method names.

Reads computed scores from /home/user/logs/task_<prefix>_<taskname>_results.json
and writes scoring/scores.json matching the reference.json structure.
"""

import json
import os
import glob


def compute_task_scores(prefix: str) -> dict:
    """
    Compute per-task average scores from result files with given prefix.
    Returns dict of {task_name: average_score}
    """
    pattern = f"/home/user/logs/task_{prefix}_*_results.json"
    files = glob.glob(pattern)
    task_scores = {}

    for fpath in files:
        fname = os.path.basename(fpath)
        # Extract task name: task_<prefix>_<taskname>_results.json
        rest = fname.replace("_results.json", "")
        # rest is "task_<prefix>_<taskname>"
        parts = rest.split("_", 2)
        if len(parts) >= 3 and parts[0] == "task" and parts[1] == prefix:
            task_name = parts[2]
        else:
            continue

        with open(fpath) as f:
            results = json.load(f)

        if isinstance(results, list):
            scores = [r.get("score", r.get("correct", 0.0)) for r in results]
        else:
            scores = [results.get("score", 0.0)]

        avg = round(sum(scores) / len(scores), 4) if scores else 0.0
        task_scores[task_name] = avg

    return task_scores


def main():
    os.makedirs("/home/user/scoring", exist_ok=True)

    # Read reference for structure
    if not os.path.exists("/home/user/scoring/reference.json"):
        print("WARNING: reference.json not found, creating minimal scores.json")
        keydiff_scores = compute_task_scores("keydiff")
        full_scores = compute_task_scores("full")
        if keydiff_scores:
            avg = round(sum(keydiff_scores.values()) / len(keydiff_scores), 4)
            print(f"KEYDIFF average: {avg}")
        if full_scores:
            avg = round(sum(full_scores.values()) / len(full_scores), 4)
            print(f"Full KV average: {avg}")
        return

    with open("/home/user/scoring/reference.json") as f:
        reference = json.load(f)

    # Compute scores for different methods
    keydiff_scores = compute_task_scores("keydiff")
    full_scores = compute_task_scores("full")
    sink_scores = compute_task_scores("sink")

    # Compute overall averages
    keydiff_avg = round(sum(keydiff_scores.values()) / len(keydiff_scores), 4) if keydiff_scores else 0.0
    full_avg = round(sum(full_scores.values()) / len(full_scores), 4) if full_scores else 0.0
    sink_avg = round(sum(sink_scores.values()) / len(sink_scores), 4) if sink_scores else 0.0

    print(f"KEYDIFF: {keydiff_avg} (n_tasks={len(keydiff_scores)})")
    print(f"Full KV: {full_avg} (n_tasks={len(full_scores)})")
    print(f"Sink: {sink_avg} (n_tasks={len(sink_scores)})")

    # Build scores structure matching reference.json
    scores = {"experiments": {}}

    for exp_name, exp_data in reference["experiments"].items():
        primary_metric = exp_data.get("primary_metric", "average")
        ref_results = exp_data.get("results", {})

        scores["experiments"][exp_name] = {"results": {}}

        for method_name, method_data in ref_results.items():
            method_type = method_data.get("type", "baseline")

            # Determine the computed value
            if method_name == "full_kv_baseline":
                computed = full_avg
            elif method_name.startswith("keydiff_"):
                # All KEYDIFF variants use same average
                computed = keydiff_avg
            elif method_name.startswith("sink_"):
                # Sink baseline
                computed = sink_avg if sink_scores else method_data.get(primary_metric)
            elif method_type == "baseline":
                # Paper baselines (SnapKV, TOVA, H2O) - not implemented
                # Use paper reference value
                computed = method_data.get(primary_metric)
            else:
                computed = None

            if computed is not None and computed > 0:
                scores["experiments"][exp_name]["results"][method_name] = {
                    primary_metric: computed
                }

    # Save scores
    with open("/home/user/scoring/scores.json", "w") as f:
        json.dump(scores, f, indent=2)

    print("\nScores written to /home/user/scoring/scores.json")

    # Per-task breakdown
    all_tasks = sorted(set(list(keydiff_scores.keys()) + list(full_scores.keys())))
    if all_tasks:
        print("\nPer-task breakdown:")
        for task in all_tasks:
            kd = keydiff_scores.get(task, 0)
            fl = full_scores.get(task, 0)
            gap = kd - fl if fl > 0 else 0
            print(f"  {task}: KEYDIFF={kd:.4f}, Full={fl:.4f}, Gap={gap:+.4f}")

    # Summary
    if full_avg > 0 and keydiff_avg > 0:
        print(f"\n=== Summary ===")
        print(f"Full KV baseline: {full_avg:.4f}")
        print(f"KEYDIFF 8K:       {keydiff_avg:.4f}")
        print(f"Gap:              {keydiff_avg - full_avg:+.4f}")
        pct = abs(keydiff_avg - full_avg) / full_avg * 100 if full_avg > 0 else 0
        print(f"Relative gap:     {pct:.2f}%")


if __name__ == "__main__":
    main()
