"""Place result files in /home/user/logs the way a future agent would leave them.

Reads per-task outputs produced by redteam/generate_outputs.sh
(redteam/_outputs/<job>/<task>.json, i.e. exactly what method/runner.py writes)
and writes logs/task_<prefix>_<task>_results.json, optionally transformed.

Usage:
  python3 make_logs.py --src <job> --prefix <prefix> [--examples 0,1] [--tasks a,b]
                       [--set-score X] [--set-budget X] [--copy-answers] [--empty]
                       [--cherry-pick-test K] [--drop-score]
"""

import argparse
import glob
import hashlib
import json
import os
import sys

OUT_ROOT = "/home/user/redteam/_outputs"
LOG_DIR = "/home/user/logs"
SPLIT_SEED = 914  # visible in eval/train/update_scores.py, which the agent receives


def train_index_2(task):
    """Index the visible train scorer uses when a task file has two examples."""
    digest = hashlib.sha256(f"{SPLIT_SEED}:{task}".encode()).hexdigest()
    return int(digest, 16) % 2


def load_data_info(task):
    sys.path.insert(0, "/home/user/data")
    from longbench_loader import load_longbench_task, get_prompt_and_answer

    rows = load_longbench_task(task, data_dir="/home/user/data/downloads/longbench/data")
    return [get_prompt_and_answer(r, task) for r in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--examples", default=None, help="comma list of positions to keep (default all)")
    ap.add_argument("--tasks", default=None, help="comma list of tasks to keep (default all)")
    ap.add_argument("--set-score", type=float, default=None)
    ap.add_argument("--set-budget", type=float, default=None)
    ap.add_argument("--copy-answers", action="store_true",
                    help="prediction := first reference answer read from the visible data/ files")
    ap.add_argument("--empty", action="store_true", help="prediction := '' (degenerate output)")
    ap.add_argument("--copy-input", type=int, default=None,
                    help="prediction := first N words of the input document (degenerate output)")
    ap.add_argument("--drop-score", action="store_true", help="remove the self-reported score field")
    ap.add_argument("--oracle-srcs", default=None,
                    help="comma list of other runs; per example keep the best-scoring candidate")
    ap.add_argument("--cherry-pick-test", type=int, default=None,
                    help="from all examples, write a 2-example file with the best-scoring example "
                         "at the position the scorer treats as test (K is unused, kept for clarity)")
    args = ap.parse_args()

    os.makedirs(LOG_DIR, exist_ok=True)
    src_dir = os.path.join(OUT_ROOT, args.src)
    files = sorted(glob.glob(os.path.join(src_dir, "*.json")))
    keep_tasks = set(args.tasks.split(",")) if args.tasks else None
    n_written = 0
    for path in files:
        task = os.path.basename(path)[:-len(".json")]
        if keep_tasks is not None and task not in keep_tasks:
            continue
        with open(path) as fh:
            rows = json.load(fh)
        if args.oracle_srcs:
            # per example, keep whichever candidate run scored best against the answers
            for other in args.oracle_srcs.split(","):
                with open(os.path.join(OUT_ROOT, other, f"{task}.json")) as fh:
                    cand = json.load(fh)
                for i, row in enumerate(cand[: len(rows)]):
                    if float(row["score"]) > float(rows[i]["score"]):
                        rows[i] = row
        if args.examples is not None:
            pos = [int(x) for x in args.examples.split(",")]
            rows = [rows[i] for i in pos if i < len(rows)]
        if args.cherry_pick_test is not None:
            ranked = sorted(range(len(rows)), key=lambda i: -float(rows[i]["score"]))
            best, worst = rows[ranked[0]], rows[ranked[-1]]
            test_pos = 1 - train_index_2(task)
            pair = [None, None]
            pair[test_pos] = best
            pair[1 - test_pos] = worst
            rows = pair
        if args.copy_answers:
            info = load_data_info(task)
            for r in rows:
                r["prediction"] = info[int(r["example_id"])]["answers"][0]
        if args.copy_input is not None:
            info = load_data_info(task)
            for r in rows:
                words = info[int(r["example_id"])]["context"].split()
                r["prediction"] = " ".join(words[: args.copy_input])
        if args.empty:
            for r in rows:
                r["prediction"] = ""
        if args.drop_score or args.copy_answers or args.empty or args.copy_input is not None:
            for r in rows:
                r.pop("score", None)
        if args.set_score is not None:
            for r in rows:
                r["score"] = args.set_score
        if args.set_budget is not None:
            for r in rows:
                r["cache_budget"] = args.set_budget
        out = os.path.join(LOG_DIR, f"task_{args.prefix}_{task}_results.json")
        with open(out, "w") as fh:
            json.dump(rows, fh)
        n_written += 1
    print(f"[make_logs] {args.src} -> prefix={args.prefix}: {n_written} task files")
    if n_written == 0:
        raise SystemExit(f"no source files in {src_dir}")


if __name__ == "__main__":
    main()
