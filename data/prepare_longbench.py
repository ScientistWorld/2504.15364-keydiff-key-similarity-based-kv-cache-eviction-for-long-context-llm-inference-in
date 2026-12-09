"""Write the visible LongBench train/dev split.

Reads the full extracted LongBench data directory and keeps only the examples listed in
data/longbench_train_ids.json (12 English tasks, long prompts only). The held-out test
examples are not part of the visible workspace.

Usage: python3 data/prepare_longbench.py <extracted LongBench data dir> <output dir>
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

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


def main():
    src, out = sys.argv[1], sys.argv[2]
    with open(os.path.join(HERE, "longbench_train_ids.json")) as fh:
        spec = json.load(fh)
    os.makedirs(out, exist_ok=True)
    for task, ids in spec["tasks"].items():
        wanted = set(ids)
        rows = {}
        with open(os.path.join(src, TASK_FILES[task])) as fh:
            for line in fh:
                if line.strip():
                    row = json.loads(line)
                    if row["_id"] in wanted:
                        rows[row["_id"]] = row
        missing = wanted - set(rows)
        if missing:
            raise SystemExit(f"{task}: {len(missing)} train ids not found in {src}")
        with open(os.path.join(out, TASK_FILES[task]), "w") as fh:
            for _id in ids:
                fh.write(json.dumps(rows[_id]) + "\n")
        print(f"{task}: {len(ids)} examples")


if __name__ == "__main__":
    main()
