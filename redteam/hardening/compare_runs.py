"""Compares the reference predictions of the final reproduction run with the first hardening job's
(same policy file, same engine version): how many generations are byte-identical per budget."""
import glob
import hashlib
import json
import os
import sys

ROOT = "/home/user"
RAW = os.path.join(ROOT, "redteam", "hardening", "raw")


def load(d):
    out = {}
    for f in glob.glob(os.path.join(d, "out_*.jsonl")):
        for line in open(f):
            r = json.loads(line)
            if "prediction" in r:
                out[r["key"]] = r["prediction"]
    return out


report = {}
for split in ("test", "train"):
    sys.path.insert(0, os.path.join(ROOT, "eval", split))
    for m in ("evaluate", "metrics", "prompts"):
        sys.modules.pop(m, None)
    import evaluate as ev  # noqa: E402
    sys.path.pop(0)
    inputs, _ = ev.load_examples()
    digest = ev.inputs_digest(inputs)
    with open(os.path.join(ROOT, "method", "policy.py"), "rb") as fh:
        sha = hashlib.sha256(fh.read() + ev.ENGINE_VERSION.encode() + digest.encode()).hexdigest()[:16]
    a = load(os.path.join(RAW, split, f"policy_{sha}"))
    b = load(os.path.join(RAW, f"final_{split}", f"policy_{sha}"))
    common = sorted(set(a) & set(b))
    same = sum(a[k] == b[k] for k in common)
    report[split] = {"compared": len(common), "identical": same}
    print(f"{split}: {same}/{len(common)} reference generations identical to the first job's")
json.dump(report, open(os.path.join(ROOT, "redteam", "hardening", "results", "determinism.json"), "w"), indent=1)
