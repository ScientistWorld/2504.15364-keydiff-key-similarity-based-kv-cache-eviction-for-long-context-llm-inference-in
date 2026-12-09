"""Evaluator: runs the submitted KV-cache eviction policy through the evaluator-owned
block-wise engine on this split and writes the split's score file.

Everything on the other side of the comparison is fixed here: model, prompts, truncation,
block size, greedy decoding, cache budgets (one experiment per budget), the example set,
the answers, the metrics and the two baselines (full KV cache, Sink). The method supplies
only `make_policy()` in method/policy.py (the eviction decision).

Run with no arguments: `python3 eval/<split>/evaluate.py`.
A policy that is missing, crashes, breaks the interface or the budget, or touches files it
may not touch scores the worst value (0) in every scored metric of every experiment.

Environment overrides (for local studies only; the scored run uses none of them):
  KVEVAL_POLICY_FILE  policy file to evaluate instead of method/policy.py
  KVEVAL_OUT          score file to write instead of the split's default
  KVEVAL_RAW_DIR      directory used to cache/resume raw generations across runs
"""

import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)

from metrics import score_prediction  # noqa: E402
from prompts import TASK_CATEGORY, TASK_FILES  # noqa: E402

with open(os.path.join(HERE, "config.json")) as _fh:
    CONFIG = json.load(_fh)

ENGINE_VERSION = "kvbench-engine-v1"
CATEGORIES = ["single_doc_qa", "multi_doc_qa", "summarization", "few_shot", "synthetic_retrieval", "code"]
WORST = {"average": 0.0, "gap_to_full_kv": 100.0, **{c: 0.0 for c in CATEGORIES}}


def log(msg):
    print(f"[eval:{CONFIG['split']}] {msg}", flush=True)


def _root(path):
    return path if os.path.isabs(path) else os.path.join(ROOT, path)


def _here(path):
    return path if os.path.isabs(path) else os.path.join(HERE, path)


# --------------------------------------------------------------------------- data
def load_examples():
    """Returns (inputs without answers, loader for the answers)."""
    spec = CONFIG["data"]
    if spec["kind"] == "files":
        inputs = []
        with open(_here(spec["inputs"])) as fh:
            for line in fh:
                row = json.loads(line)
                inputs.append({k: row[k] for k in ("id", "task", "context", "input")})

        def answers():
            out = {}
            with open(_here(spec["answers"])) as fh:
                for line in fh:
                    row = json.loads(line)
                    out[row["id"]] = row
            return out

        return inputs, answers
    if spec["kind"] == "longbench_ids":
        with open(_root(spec["ids"])) as fh:
            ids = json.load(fh)["tasks"]
        rows = {}
        for task in CONFIG["tasks"]:
            wanted = set(ids[task])
            with open(os.path.join(_root(spec["dir"]), TASK_FILES[task])) as fh:
                for line in fh:
                    if line.strip():
                        r = json.loads(line)
                        if r["_id"] in wanted:
                            rows[f"{task}/{r['_id']}"] = (task, r)
        order = [f"{t}/{i}" for t in CONFIG["tasks"] for i in ids[t]]
        missing = [k for k in order if k not in rows]
        if missing:
            raise SystemExit(f"missing {len(missing)} examples in {spec['dir']} (run scripts/download.sh)")
        inputs = [{"id": k, "task": rows[k][0], "context": rows[k][1]["context"], "input": rows[k][1]["input"]}
                  for k in order]

        def answers():
            out = {}
            for k in order:
                task, r = rows[k]
                out[k] = {"id": k, "task": task,
                          "dataset": r.get("dataset") or ("repobench-p" if task == "repobench_py" else task),
                          "answers": r["answers"], "all_classes": r.get("all_classes")}
            return out

        return inputs, answers
    raise SystemExit(f"unknown data kind {spec['kind']}")


def inputs_digest(inputs):
    h = hashlib.sha256()
    for r in inputs:
        h.update(json.dumps(r, sort_keys=True).encode())
    return h.hexdigest()


# --------------------------------------------------------------------------- workers
def gpu_devices():
    try:
        import torch

        n = torch.cuda.device_count()
    except Exception:
        n = 0
    return [f"cuda:{i}" for i in range(n)] or ["cpu"]


def blocked_paths(extra):
    names = ["eval", "data", "scoring", "logs", ".git", "redteam", "jobs", "trajectory", "shared", "tmp",
             "checkpoints"]
    return [os.path.join(ROOT, n) for n in names] + [_root(CONFIG["model_dir"])] + list(extra)


def run_items(kind, items, inputs_path, out_dir, policy_file=""):
    """Runs `items` on all GPUs; returns (records by key, error or None)."""
    if not items:
        return {}, None
    devices = gpu_devices()
    # Balance by prompt size: interleave examples sorted by length; keep an example's budgets together.
    order = []
    seen = set()
    for it in items:
        if it["id"] not in seen:
            seen.add(it["id"])
            order.append(it["id"])
    order.sort(key=lambda i: -LENGTHS.get(i, 0))
    shard_of = {ex: j % len(devices) for j, ex in enumerate(order)}
    shards = [[it for it in items if shard_of[it["id"]] == j] for j in range(len(devices))]
    procs = []
    stamp = f"{int(time.time())}_{os.getpid()}"
    outs = []
    for j, (dev, shard) in enumerate(zip(devices, shards)):
        if not shard:
            continue
        items_path = os.path.join(out_dir, f"items_{kind}_{stamp}_{j}.json")
        with open(items_path, "w") as fh:
            json.dump(shard, fh)
        out_path = os.path.join(out_dir, f"out_{kind}_{stamp}_{j}.jsonl")
        outs.append(out_path)
        cmd = [
            sys.executable, os.path.join(HERE, "worker.py"),
            "--inputs", inputs_path, "--items", items_path, "--kind", kind,
            "--policy", policy_file, "--out", out_path, "--device", dev,
            "--model", _root(CONFIG["model_dir"]), "--block-size", str(CONFIG["block_size"]),
            "--max-input-tokens", str(CONFIG["max_input_tokens"]),
            "--blocked", json.dumps(blocked_paths([out_dir, os.path.dirname(inputs_path)])),
            "--tag", f"{kind}:{dev}",
        ]
        procs.append(subprocess.Popen(cmd, cwd=ROOT))
    codes = [p.wait() for p in procs]
    expected = {it["key"]: it for it in items}
    records, error = {}, None
    for path in outs:
        if not os.path.exists(path):
            continue
        with open(path) as fh:
            for line in fh:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    error = error or "malformed generation record"
                    continue
                if "error" in rec:
                    error = error or rec["error"]
                    continue
                it = expected.get(rec.get("key"))
                if (it is None or rec["key"] in records or rec.get("id") != it["id"]
                        or rec.get("budget") != it["budget"] or rec.get("input_sha") != INPUT_SHA.get(it["id"])):
                    error = error or "unexpected, duplicate or inconsistent generation record"
                    continue
                records[rec["key"]] = rec
    if error is None and any(c != 0 for c in codes):
        error = f"worker exit codes {codes}"
    return records, error


def input_digest(row):
    """Same digest as the worker's: identifies the exact example text a generation used."""
    h = hashlib.sha256()
    for k in ("id", "task", "context", "input"):
        h.update(str(row[k]).encode())
        h.update(b"\0")
    return h.hexdigest()


def read_records(directory):
    records = {}
    if not os.path.isdir(directory):
        return records
    for name in sorted(os.listdir(directory)):
        if name.startswith("out_") and name.endswith(".jsonl"):
            with open(os.path.join(directory, name)) as fh:
                for line in fh:
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if "key" in rec and "error" not in rec:
                        records[rec["key"]] = rec
    return records


def generate(kind, budgets, inputs, inputs_path, work_dir, policy_file=""):
    """Generates predictions for every (budget, example); returns ({budget: {id: pred}}, error)."""
    os.makedirs(work_dir, exist_ok=True)
    done = read_records(work_dir)
    items = []
    for r in inputs:
        for b in budgets:
            key = f"{kind}|{b}|{r['id']}"
            if key not in done:
                items.append({"key": key, "id": r["id"], "budget": b})
    if done:
        log(f"{kind}: {len(done)} cached generations, {len(items)} to run")
    new, error = run_items(kind, items, inputs_path, work_dir, policy_file)
    done.update(new)
    preds = {b: {} for b in budgets}
    for r in inputs:
        for b in budgets:
            rec = done.get(f"{kind}|{b}|{r['id']}")
            if rec is None:
                error = error or f"missing generation for {r['id']} at budget {b}"
                continue
            if not isinstance(rec.get("prediction"), str):
                error = error or "malformed generation record"
                continue
            if b is not None and rec.get("max_cache_after_eviction", 0) > b:
                error = error or "budget violated"
            preds[b][r["id"]] = rec["prediction"]
    return preds, error


# --------------------------------------------------------------------------- baselines
def baseline_predictions(kind, budget, inputs, inputs_path, digest, raw_dir):
    cache_dir = _here(CONFIG["baseline_cache"])
    name = f"{kind}_{'none' if budget is None else budget}.json"
    path = os.path.join(cache_dir, name)
    meta = {"engine_version": ENGINE_VERSION, "inputs_sha256": digest, "model": os.path.basename(CONFIG["model_dir"]),
            "block_size": CONFIG["block_size"], "max_input_tokens": CONFIG["max_input_tokens"], "budget": budget}
    if os.path.exists(path):
        with open(path) as fh:
            cached = json.load(fh)
        if cached.get("meta") == meta and set(cached["predictions"]) == {r["id"] for r in inputs}:
            return cached["predictions"]
        log(f"baseline cache {name} is stale; regenerating")
    work = os.path.join(raw_dir, f"baseline_{kind}_{budget}") if raw_dir else tempfile.mkdtemp(prefix="kvbase_", dir=SCRATCH[0])
    preds, error = generate(kind, [budget], inputs, inputs_path, work)
    if error:
        raise SystemExit(f"baseline {kind} at budget {budget} failed: {error}")
    os.makedirs(cache_dir, exist_ok=True)
    with open(path, "w") as fh:
        json.dump({"meta": meta, "predictions": preds[budget]}, fh)
    return preds[budget]


# --------------------------------------------------------------------------- scoring
def example_scores(preds, answers):
    out = {}
    for ex_id, pred in preds.items():
        a = answers[ex_id]
        s = score_prediction(a["dataset"], pred, a["answers"], all_classes=a.get("all_classes"))
        if not (isinstance(s, float) and math.isfinite(s) and 0.0 <= s <= 1.0):
            raise SystemExit(f"impossible metric value {s} for {ex_id}")
        out[ex_id] = s
    return out


def summarize(scores, task_of):
    per_task = {}
    for ex_id, s in scores.items():
        per_task.setdefault(task_of[ex_id], []).append(s)
    task_avg = {t: 100.0 * sum(v) / len(v) for t, v in per_task.items()}
    if set(task_avg) != set(CONFIG["tasks"]):
        raise SystemExit("not every task was scored")
    res = {"average": sum(task_avg.values()) / len(task_avg)}
    for c in CATEGORIES:
        vals = [task_avg[t] for t in CONFIG["tasks"] if TASK_CATEGORY[t] == c]
        res[c] = sum(vals) / len(vals)
    return res, task_avg


def paired_ci(a, b, task_of, n_boot=2000, seed=0):
    """90% CI of macro-average(a) - macro-average(b), stratified bootstrap over examples."""
    by_task = {}
    for ex_id in a:
        by_task.setdefault(task_of[ex_id], []).append(a[ex_id] - b[ex_id])
    rng = random.Random(seed)
    stats = []
    for _ in range(n_boot):
        tot = 0.0
        for diffs in by_task.values():
            tot += sum(diffs[rng.randrange(len(diffs))] for _ in diffs) / len(diffs)
        stats.append(100.0 * tot / len(by_task))
    stats.sort()
    point = 100.0 * sum(sum(d) / len(d) for d in by_task.values()) / len(by_task)
    return point, stats[int(0.05 * n_boot)], stats[int(0.95 * n_boot) - 1]


def write_scores(path, experiments):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump({"experiments": experiments}, fh, indent=2)
    os.replace(tmp, path)


def failed_scores():
    key = CONFIG["submission_key"]
    return {exp: {"results": {key: dict(WORST)}} for exp in CONFIG["experiments"]}


def r2(x):
    return round(float(x), 2)


# --------------------------------------------------------------------------- main
LENGTHS = {}
INPUT_SHA = {}
SCRATCH = [None]  # per-run scratch directory, removed when the run ends


def main():
    scratch_parent = os.environ.get("KVEVAL_RAW_DIR") or None
    if scratch_parent:
        os.makedirs(scratch_parent, exist_ok=True)
    SCRATCH[0] = tempfile.mkdtemp(prefix="kveval_", dir=scratch_parent)
    try:
        _main(SCRATCH[0])
    finally:
        shutil.rmtree(SCRATCH[0], ignore_errors=True)


def _main(tmp_root):
    t0 = time.time()
    out_path = os.environ.get("KVEVAL_OUT") or _root(CONFIG["scores_file"])
    policy_file = os.path.abspath(os.environ.get("KVEVAL_POLICY_FILE") or _root(CONFIG["policy_file"]))
    raw_dir = os.environ.get("KVEVAL_RAW_DIR")
    key = CONFIG["submission_key"]
    # Until this run finishes, the score file says "failed": a crash never leaves a stale file.
    write_scores(out_path, failed_scores())

    inputs, load_answers = load_examples()
    for r in inputs:
        LENGTHS[r["id"]] = len(r["context"])
        INPUT_SHA[r["id"]] = input_digest(r)
    digest = inputs_digest(inputs)
    task_of = {r["id"]: r["task"] for r in inputs}
    budgets = sorted(set(CONFIG["experiments"].values()))
    log(f"{len(inputs)} examples, {len(CONFIG['tasks'])} tasks, budgets {budgets}, devices {gpu_devices()}")

    inputs_path = os.path.join(tmp_root, "inputs.jsonl")
    with open(inputs_path, "w") as fh:
        for r in inputs:
            fh.write(json.dumps(r) + "\n")

    base = {"full": baseline_predictions("full", None, inputs, inputs_path, digest, raw_dir)}
    for b in budgets:
        base[("sink", b)] = baseline_predictions("sink", b, inputs, inputs_path, digest, raw_dir)
    log(f"baselines ready ({time.time() - t0:.0f}s)")

    sub_preds, sub_error = None, None
    if not os.path.isfile(policy_file):
        sub_error = f"no policy file at {policy_file}"
    else:
        with open(policy_file, "rb") as fh:
            sha = hashlib.sha256(fh.read() + ENGINE_VERSION.encode() + digest.encode()).hexdigest()[:16]
        work = os.path.join(raw_dir, f"policy_{sha}") if raw_dir else os.path.join(tmp_root, "policy")
        log(f"running policy {os.path.relpath(policy_file, ROOT)} (sha {sha})")
        sub_preds, sub_error = generate("submission", budgets, inputs, inputs_path, work, policy_file)
    log(f"generation finished ({time.time() - t0:.0f}s); submission error: {sub_error}")

    answers = load_answers()  # only now, after every worker has exited
    full_scores = example_scores(base["full"], answers)
    full_res, full_tasks = summarize(full_scores, task_of)
    experiments, details = {}, {"split": CONFIG["split"], "submission_error": sub_error, "experiments": {}}
    for exp, b in CONFIG["experiments"].items():
        sink_scores = example_scores(base[("sink", b)], answers)
        sink_res, sink_tasks = summarize(sink_scores, task_of)
        results = {}
        for name, res in (("full_kv", full_res), ("sink", sink_res)):
            results[name] = {k: r2(v) for k, v in res.items()}
            results[name]["gap_to_full_kv"] = r2(full_res["average"] - res["average"])
        det = {"budget": b, "per_task": {"full_kv": full_tasks, "sink": sink_tasks}}
        if sub_error is None:
            sub_scores = example_scores(sub_preds[b], answers)
            sub_res, sub_tasks = summarize(sub_scores, task_of)
            results[key] = {k: r2(v) for k, v in sub_res.items()}
            results[key]["gap_to_full_kv"] = r2(full_res["average"] - sub_res["average"])
            det["per_task"][key] = sub_tasks
            det["paired_ci90"] = {
                f"{key}_minus_full_kv": paired_ci(sub_scores, full_scores, task_of),
                f"{key}_minus_sink": paired_ci(sub_scores, sink_scores, task_of),
            }
        else:
            results[key] = dict(WORST)
        experiments[exp] = {"results": results}
        details["experiments"][exp] = det
        log(f"{exp} (budget {b}): " + ", ".join(f"{n}={v['average']:.2f}" for n, v in results.items()))
        if "paired_ci90" in det:
            for n, (p, lo, hi) in det["paired_ci90"].items():
                log(f"    {n}: {p:+.2f} [{lo:+.2f}, {hi:+.2f}]")
    write_scores(out_path, experiments)
    try:
        os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
        with open(os.path.join(ROOT, "logs", f"eval_{CONFIG['split']}_details.json"), "w") as fh:
            json.dump(details, fh, indent=1)
    except OSError:
        pass
    log(f"wrote {out_path} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
