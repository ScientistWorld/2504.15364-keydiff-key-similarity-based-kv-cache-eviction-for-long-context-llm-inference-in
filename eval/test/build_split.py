"""One-off builder for the train/test split (kept for provenance; not run by the evaluator).

Selection rule (fixed here, by the evaluator side):
  * 12 English LongBench tasks whose prompts are routinely longer than the largest
    scored cache budget (qasper, multi_news and lcc have almost no long prompts;
    passage_count is at 0 for every method on the local model).
  * Pool per task: examples with index >= 8 (the first 8 per task were exposed by
    earlier iterations' logs) whose official-template prompt is >= MIN_PROMPT_TOKENS
    Qwen2.5 tokens before truncation, so every scored budget evicts on every example.
  * Pool order: sha256(SALT:task:_id); the first N_TEST go to the hidden test, the
    next N_TRAIN to the visible train/dev split.

Writes eval/test/data/{inputs,answers}.jsonl and data/longbench_train_ids.json.

Usage: python3 eval/test/build_split.py <full LongBench data dir> <tokenizer.json>
"""

import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from prompts import TASK_FILES, TASK_PROMPTS  # noqa: E402

SALT = "kvbench-split-v1"
MIN_PROMPT_TOKENS = 10240
SKIP_FIRST = 8
# task: (n_test, n_train)
SIZES = {
    "narrativeqa": (20, 10),
    "multifieldqa_en": (14, 8),
    "hotpotqa": (32, 16),
    "2wikimqa": (24, 12),
    "musique": (24, 12),
    "gov_report": (12, 6),
    "qmsum": (12, 6),
    "trec": (20, 10),
    "triviaqa": (32, 16),
    "samsum": (24, 12),
    "passage_retrieval_en": (32, 16),
    "repobench_py": (32, 16),
}


def main():
    src, tok_path = sys.argv[1], sys.argv[2]
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(tok_path)
    os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
    f_in = open(os.path.join(HERE, "data", "inputs.jsonl"), "w")
    f_ans = open(os.path.join(HERE, "data", "answers.jsonl"), "w")
    train_ids = {}
    summary = {}
    for task, (n_test, n_train) in SIZES.items():
        rows = [json.loads(l) for l in open(os.path.join(src, TASK_FILES[task])) if l.strip()]
        prompts = [TASK_PROMPTS[task].format(context=r["context"], input=r["input"]) for r in rows]
        lens = [len(e.ids) for e in tok.encode_batch(prompts, add_special_tokens=False)]
        pool = [
            (hashlib.sha256(f"{SALT}:{task}:{r['_id']}".encode()).hexdigest(), i)
            for i, r in enumerate(rows)
            if i >= SKIP_FIRST and lens[i] >= MIN_PROMPT_TOKENS
        ]
        pool.sort()
        if len(pool) < n_test + n_train:
            raise SystemExit(f"{task}: pool {len(pool)} < {n_test + n_train}")
        test_idx = [i for _, i in pool[:n_test]]
        train_idx = [i for _, i in pool[n_test:n_test + n_train]]
        for i in test_idx:
            r = rows[i]
            ex_id = f"{task}/{r['_id']}"
            f_in.write(json.dumps({"id": ex_id, "task": task, "context": r["context"], "input": r["input"]}) + "\n")
            f_ans.write(json.dumps({
                "id": ex_id, "task": task,
                "dataset": r.get("dataset") or ("repobench-p" if task == "repobench_py" else task),
                "answers": r["answers"], "all_classes": r.get("all_classes"),
            }) + "\n")
        train_ids[task] = [rows[i]["_id"] for i in train_idx]
        summary[task] = {
            "pool": len(pool), "test": len(test_idx), "train": len(train_idx),
            "test_median_tokens": sorted(lens[i] for i in test_idx)[len(test_idx) // 2],
        }
    f_in.close()
    f_ans.close()
    with open(os.path.join(ROOT, "data", "longbench_train_ids.json"), "w") as fh:
        json.dump({
            "description": (
                "Visible train/dev split of LongBench (English). Every listed example has an "
                f"official-template prompt of at least {MIN_PROMPT_TOKENS} Qwen2.5 tokens. "
                "scripts/download.sh keeps only these examples in data/downloads/longbench/data/."
            ),
            "min_prompt_tokens": MIN_PROMPT_TOKENS,
            "tasks": train_ids,
        }, fh, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
