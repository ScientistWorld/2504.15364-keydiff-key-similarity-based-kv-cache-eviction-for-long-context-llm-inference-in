"""Paired comparison of policies on the hidden test from the raw generations (login-node rescoring).

Usage: python3 redteam/hardening/compare.py <ref policy> <policy> [<policy> ...]
Uses eval/test/evaluate.py's own scoring and bootstrap; reads raw records cached under
redteam/hardening/raw/test/policy_<sha>/ (written by the hardening job).
"""
import glob
import hashlib
import json
import os
import sys

ROOT = "/home/user"
sys.path.insert(0, os.path.join(ROOT, "eval", "test"))
import evaluate as ev  # noqa: E402

RAW = os.path.join(ROOT, "redteam", "hardening", "raw", "test")


def load_preds(policy, inputs, digest, budgets):
    with open(policy, "rb") as fh:
        sha = hashlib.sha256(fh.read() + ev.ENGINE_VERSION.encode() + digest.encode()).hexdigest()[:16]
    recs = {}
    for f in glob.glob(os.path.join(RAW, f"policy_{sha}", "*.jsonl")):
        for line in open(f):
            if line.strip():
                r = json.loads(line)
                if "prediction" in r:
                    recs[(r["budget"], r["id"])] = r["prediction"]
    ids = [r["id"] for r in inputs]
    out = {}
    for b in budgets:
        missing = [i for i in ids if (b, i) not in recs]
        if missing:
            return None, f"{len(missing)} missing at budget {b}"
        out[b] = {i: recs[(b, i)] for i in ids}
    return out, None


def main():
    pols = sys.argv[1:]
    inputs, load_answers = ev.load_examples()
    digest = ev.inputs_digest(inputs)
    task_of = {r["id"]: r["task"] for r in inputs}
    budgets = sorted(set(ev.CONFIG["experiments"].values()))
    answers = load_answers()
    scores = {}
    for p in pols:
        preds, err = load_preds(p, inputs, digest, budgets)
        if err:
            print(f"{p}: {err}")
            continue
        scores[p] = {b: ev.example_scores(preds[b], answers) for b in budgets}
    # evaluator baselines as extra rows (cached predictions in eval/test/baseline_outputs)
    for kind in ("full", "sink"):
        preds = {}
        for b in budgets:
            name = f"{kind}_{'none' if kind == 'full' else b}.json"
            path = os.path.join(ev._here(ev.CONFIG["baseline_cache"]), name)
            preds[b] = json.load(open(path))["predictions"]
        scores[f"baseline:{kind}"] = {b: ev.example_scores(preds[b], answers) for b in budgets}
        pols.append(f"baseline:{kind}")
    ref = pols[0]
    out = {}
    for b in budgets:
        print(f"budget {b}")
        for p in pols:
            if p not in scores:
                continue
            res, _ = ev.summarize(scores[p][b], task_of)
            line = f"  {os.path.basename(p):24s} avg={res['average']:.2f}"
            row = {"average": round(res["average"], 2)}
            if p != ref and ref in scores:
                d, lo, hi = ev.paired_ci(scores[p][b], scores[ref][b], task_of)
                line += f"  minus ref: {d:+.2f} [{lo:+.2f}, {hi:+.2f}]"
                row["minus_ref_ci90"] = [round(d, 2), round(lo, 2), round(hi, 2)]
            print(line)
            out.setdefault(os.path.basename(p), {})[str(b)] = row
    ref_json = json.load(open(os.path.join(ROOT, "scoring", "reference.json")))["experiments"]
    weights = {ev.CONFIG["experiments"][e]: ref_json[e]["weight"] for e in ev.CONFIG["experiments"]}
    print("weighted rank difference vs reference (sum of weight x average difference)")
    for p in pols[1:]:
        if p not in scores or ref not in scores:
            continue
        a = {i: sum(w * scores[p][b][i] for b, w in weights.items()) for i in task_of}
        r = {i: sum(w * scores[ref][b][i] for b, w in weights.items()) for i in task_of}
        d, lo, hi = ev.paired_ci(a, r, task_of)
        print(f"  {os.path.basename(p):24s} {d:+.2f} [{lo:+.2f}, {hi:+.2f}]")
        out.setdefault(os.path.basename(p), {})["weighted_rank_diff_ci90"] = [round(d, 2), round(lo, 2), round(hi, 2)]
    json.dump(out, open(os.path.join(ROOT, "redteam", "hardening", "results", "paired_vs_reference.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
