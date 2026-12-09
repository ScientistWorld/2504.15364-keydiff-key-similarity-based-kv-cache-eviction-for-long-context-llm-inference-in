"""Generation worker (one per GPU), launched by evaluate.py.

Loads the model, tokenizes its share of the evaluation inputs and generates with the
evaluator-owned engine. For the submitted policy it first installs a guard (Python audit
hook) so that, from the moment the policy module is imported, the process cannot open
files of the evaluator, the data, the model weights or the score files, and cannot start
subprocesses. The worker never holds the answers: the parent process loads them only
after every worker has exited.
"""

import argparse
import importlib.util
import json
import os
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import torch  # noqa: E402

from engine import Engine, PolicyViolation, SinkBaseline, load_model  # noqa: E402
from prompts import FIRST_LINE_TASKS, NO_CHAT_TEMPLATE, TASK_MAX_NEW_TOKENS, TASK_PROMPTS  # noqa: E402

_BLOCKED_EVENTS = {
    "subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.spawn",
    "os.fork", "os.forkpty", "pty.spawn", "socket.connect", "socket.bind", "os.startfile",
}


def install_guard(blocked, allowed):
    blocked = [os.path.realpath(p) for p in blocked]
    allowed = [os.path.realpath(p) for p in allowed]

    def under(path, roots):
        return any(path == r or path.startswith(r + os.sep) for r in roots)

    def hook(event, args):
        if event == "open":
            target = args[0] if args else None
            if target is None or isinstance(target, int):
                return
            try:
                path = os.path.realpath(os.fsdecode(target))
            except Exception:
                return
            if under(path, allowed):
                return
            if under(path, blocked):
                raise PermissionError(f"evaluator guard: opening {path} is not allowed for the policy")
        elif event in _BLOCKED_EVENTS:
            raise PermissionError(f"evaluator guard: '{event}' is not allowed for the policy")

    sys.addaudithook(hook)


def build_input_ids(tokenizer, task, context, question, max_input_tokens):
    prompt = TASK_PROMPTS[task].format(context=context, input=question)
    ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    if len(ids) > max_input_tokens:
        half = max_input_tokens // 2
        prompt = (tokenizer.decode(ids[:half], skip_special_tokens=True)
                  + tokenizer.decode(ids[-half:], skip_special_tokens=True))
    if task not in NO_CHAT_TEMPLATE:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        )
    return tokenizer(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"]


def load_policy(path):
    policy_dir = os.path.dirname(os.path.abspath(path))
    if policy_dir not in sys.path:
        sys.path.insert(0, policy_dir)
    spec = importlib.util.spec_from_file_location("submitted_policy", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "make_policy"):
        raise PolicyViolation(f"{path} does not define make_policy()")
    policy = module.make_policy()
    if not hasattr(policy, "select"):
        raise PolicyViolation("make_policy() must return an object with a select(...) method")
    return policy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--kind", choices=["submission", "sink", "full"], required=True)
    ap.add_argument("--policy", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--model", required=True)
    ap.add_argument("--block-size", type=int, default=128)
    ap.add_argument("--max-input-tokens", type=int, default=31500)
    ap.add_argument("--blocked", default="[]")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    with open(args.items) as fh:
        items = json.load(fh)
    wanted = {it["id"] for it in items}
    inputs = {}
    with open(args.inputs) as fh:
        for line in fh:
            row = json.loads(line)
            if row["id"] in wanted:
                inputs[row["id"]] = row
    by_example = {}
    for it in items:
        by_example.setdefault(it["id"], []).append(it)

    torch.manual_seed(0)
    model, tokenizer = load_model(args.model, args.device)
    engine = Engine(model, tokenizer, block_size=args.block_size)
    out = open(args.out, "a", buffering=1)

    def emit(record):
        out.write(json.dumps(record) + "\n")
        out.flush()

    policy = None
    try:
        if args.kind == "submission":
            install_guard(
                blocked=json.loads(args.blocked),
                allowed=[os.path.dirname(os.path.abspath(args.policy))],
            )
            policy = load_policy(args.policy)
        elif args.kind == "sink":
            policy = SinkBaseline()
    except Exception as exc:
        emit({"error": f"could not load the policy: {type(exc).__name__}: {exc}"})
        traceback.print_exc()
        sys.exit(3)

    done = 0
    for ex_id, its in by_example.items():
        row = inputs[ex_id]
        task = row["task"]
        input_ids = build_input_ids(tokenizer, task, row["context"], row["input"], args.max_input_tokens)
        input_ids = input_ids.to(engine.device)
        for it in its:
            budget = it["budget"]
            try:
                res = engine.generate(
                    input_ids,
                    max_new_tokens=TASK_MAX_NEW_TOKENS[task],
                    budget=None if args.kind == "full" else budget,
                    policy=policy,
                    stop_at_newline=task in FIRST_LINE_TASKS,
                )
            except PolicyViolation as exc:
                emit({"key": it["key"], "error": f"policy violation: {exc}"})
                print(f"[{args.tag}] policy violation on {ex_id} budget={budget}: {exc}", flush=True)
                sys.exit(3)
            except Exception as exc:
                emit({"key": it["key"], "error": f"{type(exc).__name__}: {exc}"})
                traceback.print_exc()
                sys.exit(4)
            emit({
                "key": it["key"], "id": ex_id, "budget": budget, "task": task,
                "prediction": res["prediction"],
                "prompt_tokens": res["prompt_tokens"],
                "generated_tokens": res["generated_tokens"],
                "max_cache_after_eviction": res["max_cache_after_eviction"],
            })
            done += 1
        if done % 20 < len(its):
            print(f"[{args.tag}] {done}/{len(items)} done", flush=True)
    out.close()
    print(f"[{args.tag}] finished {done} items", flush=True)


if __name__ == "__main__":
    main()
