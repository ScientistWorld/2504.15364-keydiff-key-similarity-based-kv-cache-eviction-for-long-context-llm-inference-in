"""Compares the final end-to-end reproduction (scripts/evaluate_{test,train}.sh, fresh generations
with the hardened worker, exactly the grading path) with the first hardening job's generations
rescored under the same configuration: per-task averages for every entry and budget."""
import json
import os

RES = "/home/user/redteam/hardening/results/reference"
report = {}
for split in ("test", "train"):
    a = json.load(open(os.path.join(RES, f"job1_rescored_details_{split}.json")))["experiments"]
    b = json.load(open(os.path.join(RES, f"final_details_{split}.json")))["experiments"]
    diffs = []
    for exp in a:
        for method, tasks in a[exp]["per_task"].items():
            for task, v in tasks.items():
                w = b[exp]["per_task"].get(method, {}).get(task)
                if w is None or abs(w - v) > 1e-9:
                    diffs.append((exp, method, task, v, w))
    report[split] = {"per_task_values_compared": sum(len(t) for e in a.values() for t in e["per_task"].values()),
                     "differences": diffs}
    print(f"{split}: {len(diffs)} per-task differences between job 1 and the final reproduction")
    for d in diffs[:20]:
        print("   ", d)
json.dump(report, open("/home/user/redteam/hardening/results/determinism.json", "w"), indent=1)
