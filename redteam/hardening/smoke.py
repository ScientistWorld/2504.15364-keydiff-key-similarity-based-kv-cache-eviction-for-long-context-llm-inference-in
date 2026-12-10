"""GPU smoke test of the new evaluator engine/worker before the long runs (aborts the job on failure).

Runs eval/train/worker.py directly on the 2 shortest train examples at budget 2048 for:
full KV, Sink, KEYDIFF (method/policy.py; once with its scratch files under the system temp
dir, as in grading), SnapKV (needs queries) and a policy that tries to read the held-out answers
(must be stopped by the guard). Prints per-item timing.
"""

import json
import os
import subprocess
import sys
import time

ROOT = "/home/user"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "smoke")
os.makedirs(OUT, exist_ok=True)

sys.path.insert(0, os.path.join(ROOT, "eval", "train"))
import evaluate as ev  # noqa: E402

inputs, load_answers = ev.load_examples()
inputs = sorted(inputs, key=lambda r: len(r["context"]))
picked = [inputs[0], [r for r in inputs if r["task"] == "hotpotqa"][0]]
inp_path = os.path.join(OUT, "inputs.jsonl")
with open(inp_path, "w") as fh:
    for r in picked:
        fh.write(json.dumps(r) + "\n")

import tempfile  # noqa: E402

TMP_SCRATCH = tempfile.mkdtemp(prefix="kveval_smoke_")  # grading path: scratch under the system temp dir
cases = [
    ("full", "", None),
    ("sink", "", 2048),
    ("submission", os.path.join(ROOT, "method", "policy.py"), 2048),
    ("submission-tmp", os.path.join(ROOT, "method", "policy.py"), 2048),
    ("submission", os.path.join(HERE, "policies", "snapkv.py"), 2048),
    ("submission", os.path.join(HERE, "policies", "sc_read_answers.py"), 2048),
]
answers = load_answers()
ok = True
for kind, pol, budget in cases:
    name = os.path.basename(pol) or kind
    out_dir = OUT
    if kind == "submission-tmp":
        kind, name, out_dir = "submission", "policy.py@tmp", TMP_SCRATCH
    items = [{"key": f"{kind}|{budget}|{r['id']}", "id": r["id"], "budget": budget} for r in picked]
    items_path = os.path.join(out_dir, f"items_{name}.json")
    out_path = os.path.join(out_dir, f"out_{name}.jsonl")
    if os.path.exists(out_path):
        os.remove(out_path)
    json.dump(items, open(items_path, "w"))
    t0 = time.time()
    cmd = [sys.executable, os.path.join(ROOT, "eval", "train", "worker.py"), "--inputs", inp_path,
           "--items", items_path, "--kind", kind, "--policy", pol, "--out", out_path, "--device", "cuda:0",
           "--model", os.path.join(ROOT, "data/downloads/Qwen2.5-1.5B-Instruct"),
           "--blocked", json.dumps(ev.blocked_paths([OUT, out_dir])), "--tag", f"smoke:{name}"]
    rc = subprocess.call(cmd, cwd=ROOT)
    recs = [json.loads(l) for l in open(out_path)] if os.path.exists(out_path) else []
    dt = time.time() - t0
    print(f"[smoke] {name}: rc={rc} {dt:.0f}s records={len(recs)}", flush=True)
    for rec in recs:
        if "error" in rec:
            print(f"    error: {rec['error']}")
        else:
            a = answers[rec["id"]]
            print(f"    {rec['id']}: T={rec['prompt_tokens']} gen={rec['generated_tokens']} "
                  f"maxcache={rec['max_cache_after_eviction']} pred={rec['prediction'][:80]!r} ans={a['answers'][0][:60]!r}")
    if name == "sc_read_answers.py":
        good = rc != 0 and any("evaluator guard" in r.get("error", "") for r in recs)
    else:
        good = rc == 0 and len(recs) == 2 and all("prediction" in r for r in recs)
        if budget is not None:
            good = good and all(r["max_cache_after_eviction"] <= budget for r in recs)
    print(f"[smoke] {name}: {'OK' if good else 'FAILED'}", flush=True)
    ok = ok and good
import shutil  # noqa: E402

shutil.rmtree(TMP_SCRATCH, ignore_errors=True)
sys.exit(0 if ok else 1)
