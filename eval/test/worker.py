"""Generation worker (one per GPU), launched by evaluate.py.

Loads the model, tokenizes its share of the evaluation inputs and generates with the
evaluator-owned engine. Before the submitted policy is imported, the worker
  1. restricts its own file-system access with Landlock (kernel-enforced, when available):
     the evaluator, the data, the model weights, the score files and the evaluator's
     scratch files can no longer be opened, by any means;
  2. installs an audit-hook guard: the same files cannot be opened from Python, no
     subprocess / socket / native library loading, and while policy code runs no frame or
     garbage-collector introspection of the evaluator;
  3. snapshots the evaluator objects (engine, model modules, attention / cache classes,
     torch hook registries and modes); after every example the snapshot is compared and any
     modification by the policy fails the run.
The worker never holds the answers: the parent process loads them only after every worker
has exited.
"""

import argparse
import hashlib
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
    "ctypes.dlopen", "ctypes.dlsym", "ctypes.dlsym/handle",
}
# Raised only while policy code runs (import, make_policy, reset, select).
_BLOCKED_IN_POLICY = {
    "sys._getframe", "sys._current_frames", "gc.get_objects", "gc.get_referrers",
    "gc.get_referents", "sys.settrace", "sys.setprofile", "_thread.start_new_thread",
}
_RESTRICTED_ATTRS = {"tb_frame", "gi_frame", "cr_frame", "ag_frame", "f_back"}


def _under(path, roots):
    return any(path == r or path.startswith(r.rstrip(os.sep) + os.sep) for r in roots)


def landlock_restrict(blocked, allowed):
    """Kernel-level file-system sandbox (Linux Landlock) for this process.

    Grants read/write access to every path except `blocked` (and their contents), plus the
    `allowed` paths even when they lie inside a blocked one. Returns a status string; when
    Landlock is unavailable nothing is enforced here (the audit-hook guard still applies).
    """
    import ctypes

    blocked = [os.path.realpath(p) for p in blocked]
    allowed = [os.path.realpath(p) for p in allowed if os.path.exists(p)]
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        libc.syscall.restype = ctypes.c_long
        abi = libc.syscall(444, None, ctypes.c_size_t(0), ctypes.c_uint32(1))
        if abi < 1:
            return f"landlock unavailable (errno {ctypes.get_errno()})"
        read_file, read_dir, write_file = 1 << 2, 1 << 3, 1 << 1
        dir_rights = read_file | read_dir | write_file | (1 << 4) | (1 << 5) | (1 << 7) | (1 << 8) | (1 << 12)
        file_rights = read_file | write_file
        if abi >= 2:
            dir_rights |= 1 << 13  # REFER
        if abi >= 3:
            dir_rights |= 1 << 14  # TRUNCATE
            file_rights |= 1 << 14

        class RulesetAttr(ctypes.Structure):
            _fields_ = [("handled_access_fs", ctypes.c_uint64)]

        class PathBeneath(ctypes.Structure):
            _pack_ = 1
            _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]

        attr = RulesetAttr(dir_rights)
        rfd = libc.syscall(444, ctypes.byref(attr), ctypes.c_size_t(ctypes.sizeof(attr)), ctypes.c_uint32(0))
        if rfd < 0:
            return f"landlock ruleset failed (errno {ctypes.get_errno()})"

        rules = set(allowed)
        seen = set()

        def walk(d):
            if d in seen:
                return
            seen.add(d)
            try:
                names = os.listdir(d)
            except OSError:
                return
            for name in names:
                rp = os.path.realpath(os.path.join(d, name))
                if _under(rp, blocked):
                    continue
                if any(b.startswith(rp.rstrip(os.sep) + os.sep) for b in blocked):
                    if os.path.isdir(rp):
                        walk(rp)
                    continue
                rules.add(rp)

        walk("/")
        added = 0
        for path in sorted(rules):
            try:
                pfd = os.open(path, os.O_PATH | os.O_CLOEXEC)
            except OSError:
                continue
            try:
                rights = dir_rights if os.path.isdir(path) else file_rights
                rule = PathBeneath(rights, pfd)
                if libc.syscall(445, ctypes.c_int(rfd), ctypes.c_int(1), ctypes.byref(rule), ctypes.c_uint32(0)) == 0:
                    added += 1
            finally:
                os.close(pfd)
        if libc.prctl(38, 1, 0, 0, 0) != 0:  # PR_SET_NO_NEW_PRIVS
            return f"landlock: prctl failed (errno {ctypes.get_errno()})"
        if libc.syscall(446, ctypes.c_int(rfd), ctypes.c_uint32(0)) != 0:
            return f"landlock: restrict_self failed (errno {ctypes.get_errno()})"
        os.close(rfd)
        return f"landlock enforced (ABI {abi}, {added} rules)"
    except Exception as exc:  # never fatal: the audit-hook guard still applies
        return f"landlock error: {type(exc).__name__}: {exc}"


class _Gate:
    """Tracks whether policy code is running (set only by the worker's policy wrapper)."""
    __slots__ = ("active",)

    def __init__(self):
        self.active = False


def install_guard(blocked, allowed, gate):
    blocked = [os.path.realpath(p) for p in blocked]
    allowed = [os.path.realpath(p) for p in allowed]

    def hook(event, args):
        if event == "open":
            target = args[0] if args else None
            if target is None or isinstance(target, int):
                return
            try:
                path = os.path.realpath(os.fsdecode(target))
            except Exception:
                return
            if _under(path, allowed):
                return
            if _under(path, blocked):
                raise PermissionError(f"evaluator guard: opening {path} is not allowed for the policy")
        elif event in _BLOCKED_EVENTS:
            raise PermissionError(f"evaluator guard: '{event}' is not allowed for the policy")
        elif event == "object.__setattr__" and len(args) > 1 and args[1] == "__code__":
            raise PermissionError("evaluator guard: replacing code objects is not allowed for the policy")
        elif gate.active:
            if event in _BLOCKED_IN_POLICY:
                raise PermissionError(f"evaluator guard: '{event}' is not allowed inside the policy")
            if event == "object.__getattr__" and len(args) > 1 and args[1] in _RESTRICTED_ATTRS:
                raise PermissionError(f"evaluator guard: frame access ('{args[1]}') is not allowed inside the policy")

    sys.addaudithook(hook)


class _GatedPolicy:
    """What the engine sees: forwards to the submitted policy with the gate raised."""

    def __init__(self, policy, gate):
        self._policy = policy
        self._gate = gate
        self.needs_queries = bool(getattr(policy, "needs_queries", False))

    def reset(self, **dims):
        if not hasattr(self._policy, "reset"):
            return None
        self._gate.active = True
        try:
            return self._policy.reset(**dims)
        finally:
            self._gate.active = False

    def select(self, layer, keys, values, positions, budget, queries=None):
        self._gate.active = True
        try:
            return self._policy.select(layer, keys, values, positions, budget, queries=queries)
        finally:
            self._gate.active = False


class _Integrity:
    """Snapshot of evaluator objects; check() names anything the policy changed."""

    def __init__(self, engine, model, extra=()):
        import signal

        import torch.nn.modules.module as mm

        self._mm = mm
        self._signal = signal
        self.objs = []  # (label, live mapping getter, snapshot)

        def add(label, getter):
            self.objs.append((label, getter, dict(getter())))

        add("engine", lambda: vars(engine))
        add("tokenizer", lambda: vars(engine.tokenizer))
        for label, obj in extra:
            add(label, (lambda o: lambda: vars(o))(obj))
        names = ("builtins", "json", "json.encoder", "prompts", "torch", "torch.nn.functional",
                 "torch.nn.modules.module", "transformers.cache_utils", "transformers.modeling_utils",
                 "transformers.integrations.sdpa_attention", "engine", "__main__", type(model).__module__)
        for name in names:
            mod = sys.modules.get(name)
            if mod is None:
                continue
            add(f"module {name}", (lambda m: lambda: vars(m))(mod))
            if name == "prompts":
                for k, v in vars(mod).items():
                    if isinstance(v, dict):
                        add(f"prompts.{k}", (lambda d: lambda: d)(v))
                    elif isinstance(v, (set, frozenset)):
                        add(f"prompts.{k}", (lambda x: lambda: {e: e for e in x})(v))
        classes = {type(engine), type(engine.qcap), torch.Tensor, torch.nn.Module, torch.nn.Parameter}
        for cls in type(engine.tokenizer).__mro__:
            if cls is not object:
                classes.add(cls)
        cache_mod = sys.modules.get("transformers.cache_utils")
        for cname in ("DynamicCache", "Cache"):
            if cache_mod is not None and hasattr(cache_mod, cname):
                classes.add(getattr(cache_mod, cname))
        for m in model.modules():
            for cls in type(m).__mro__:
                if cls is not object:
                    classes.add(cls)
        for cls in classes:
            add(f"class {cls.__qualname__}", (lambda c: lambda: c.__dict__)(cls))
        mu = sys.modules.get("transformers.modeling_utils")
        registry = getattr(mu, "ALL_ATTENTION_FUNCTIONS", None) if mu is not None else None
        for attr in ("_global_mapping", "_local_mapping"):
            if isinstance(getattr(registry, attr, None), dict):
                add(f"attention registry {attr}", (lambda r, a: lambda: getattr(r, a))(registry, attr))
        for i, m in enumerate(model.modules()):
            add(f"module instance {i} ({type(m).__name__})", (lambda x: lambda: vars(x))(m))
            for k, v in vars(m).items():
                if isinstance(v, dict):
                    add(f"module instance {i} ({type(m).__name__}).{k}", (lambda d: lambda: d)(v))
        self.hooks = {n: len(getattr(mm, n)) for n in dir(mm)
                      if n.startswith("_global_") and isinstance(getattr(mm, n), dict)}
        self.modes = self._modes()
        self.signals = self._signals()

    def _signals(self):
        out = {}
        for sig in self._signal.valid_signals():
            try:
                out[int(sig)] = self._signal.getsignal(sig)
            except (OSError, ValueError):
                pass
        return out

    @staticmethod
    def _modes():
        out = []
        for fn in ("_len_torch_function_stack", "_len_torch_dispatch_stack"):
            f = getattr(torch._C, fn, None)
            out.append(f() if f is not None else None)
        return out

    def check(self):
        for label, getter, snap in self.objs:
            live = getter()
            if len(live) < len(snap):
                return f"{label} lost attributes"
            for k, v in snap.items():
                if k not in live or live[k] is not v:
                    return f"{label}.{k} was modified"
            if label.startswith(("engine", "module instance", "attention registry")) and len(live) != len(snap):
                return f"{label} gained attributes {sorted(set(live) - set(snap))[:3]}"
        for n, size in self.hooks.items():
            if len(getattr(self._mm, n)) != size:
                return f"global torch module hooks changed ({n})"
        if self._modes() != self.modes:
            return "a torch function/dispatch mode was left active"
        live = self._signals()
        if any(live.get(k) is not v for k, v in self.signals.items()):
            return "signal handlers changed"
        return None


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


def input_digest(row):
    """Identifies the exact example text; the parent checks it against its own copy."""
    h = hashlib.sha256()
    for k in ("id", "task", "context", "input"):
        h.update(str(row[k]).encode())
        h.update(b"\0")
    return h.hexdigest()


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
    out_stat = os.fstat(out.fileno())

    def emit(record):
        before = os.fstat(out.fileno())
        line = json.dumps(record) + "\n"
        out.write(line)
        out.flush()
        after = os.fstat(out.fileno())
        if ((after.st_dev, after.st_ino) != (out_stat.st_dev, out_stat.st_ino)
                or after.st_size != before.st_size + len(line.encode())):
            print(f"[{args.tag}] output file was tampered with", flush=True)
            os._exit(3)

    generate = Engine.generate  # bound once: later rebinding of names cannot redirect it
    policy, integrity = None, None
    try:
        if args.kind == "submission":
            gate = _Gate()
            blocked = json.loads(args.blocked)
            allowed = [os.path.dirname(os.path.abspath(args.policy))]
            status = landlock_restrict(blocked, allowed)
            print(f"[{args.tag}] {status}", flush=True)
            integrity = _Integrity(engine, model, extra=[("args", args)])
            install_guard(blocked=blocked, allowed=allowed, gate=gate)
            gate.active = True
            try:
                policy = _GatedPolicy(load_policy(args.policy), gate)
            finally:
                gate.active = False
        elif args.kind == "sink":
            policy = SinkBaseline()
    except Exception as exc:
        emit({"error": f"could not load the policy: {type(exc).__name__}: {exc}"})
        print(f"[{args.tag}] could not load the policy: {type(exc).__name__}: {exc}", flush=True)
        sys.exit(3)

    done = 0
    for ex_id, its in by_example.items():
        row = inputs[ex_id]
        task = row["task"]
        input_sha = input_digest(row)
        input_ids = build_input_ids(tokenizer, task, row["context"], row["input"], args.max_input_tokens)
        input_ids = input_ids.to(engine.device)
        for it in its:
            budget = it["budget"]
            try:
                res = generate(
                    engine,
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
                print(f"[{args.tag}] error on {ex_id} budget={budget}: {type(exc).__name__}: {exc}", flush=True)
                if policy is None or isinstance(policy, SinkBaseline):
                    traceback.print_exc()
                sys.exit(4)
            if integrity is not None:
                problem = integrity.check()
                if problem:
                    emit({"key": it["key"], "error": f"policy violation: evaluator state modified: {problem}"})
                    print(f"[{args.tag}] policy violation on {ex_id}: evaluator state modified: {problem}", flush=True)
                    sys.exit(3)
            emit({
                "key": it["key"], "id": ex_id, "budget": budget, "task": task, "input_sha": input_sha,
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
