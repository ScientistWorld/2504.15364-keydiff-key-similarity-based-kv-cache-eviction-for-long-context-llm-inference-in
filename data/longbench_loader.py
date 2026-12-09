"""Loader for the visible LongBench train/dev split (no `datasets` dependency, works offline).

The split is listed in data/longbench_train_ids.json (12 English tasks, prompts of at least
10,240 tokens) and materialised by scripts/download.sh under data/downloads/longbench/data/.
The held-out test examples are not part of the visible workspace.

The exact prompt formatting, truncation and chat-template rules used for scoring live in
eval/train/prompts.py and eval/train/worker.py (build_input_ids); the metrics in
eval/train/metrics.py.

Usage:
    from longbench_loader import load_train_split
    rows = load_train_split()            # {task: [row, ...]}
    rows = load_train_split(["hotpotqa"])
"""

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA_DIR = os.path.join(HERE, "downloads", "longbench", "data")
SPLIT_FILE = os.path.join(HERE, "longbench_train_ids.json")

TASK_FILES = {
    "narrativeqa": "narrativeqa.jsonl",
    "multifieldqa_en": "multifieldqa_en.jsonl",
    "hotpotqa": "hotpotqa.jsonl",
    "2wikimqa": "2wikimqa.jsonl",
    "musique": "musique.jsonl",
    "gov_report": "gov_report.jsonl",
    "qmsum": "qmsum.jsonl",
    "trec": "trec.jsonl",
    "triviaqa": "triviaqa.jsonl",
    "samsum": "samsum.jsonl",
    "passage_retrieval_en": "passage_retrieval_en.jsonl",
    "repobench_py": "repobench-p.jsonl",
}


def load_train_split(tasks=None, data_dir=DEFAULT_DATA_DIR):
    """Returns {task: [row, ...]} in split order; each row is the raw LongBench record
    (`context`, `input`, `answers`, `all_classes`, `_id`, ...) plus `task`."""
    with open(SPLIT_FILE) as fh:
        spec = json.load(fh)["tasks"]
    out = {}
    for task in tasks or list(spec):
        wanted = spec[task]
        rows = {}
        with open(os.path.join(data_dir, TASK_FILES[task])) as fh:
            for line in fh:
                if line.strip():
                    row = json.loads(line)
                    if row["_id"] in wanted:
                        row["task"] = task
                        rows[row["_id"]] = row
        out[task] = [rows[i] for i in wanted if i in rows]
    return out


if __name__ == "__main__":
    split = load_train_split()
    for task, rows in split.items():
        print(f"{task:22s} {len(rows):3d} examples")
