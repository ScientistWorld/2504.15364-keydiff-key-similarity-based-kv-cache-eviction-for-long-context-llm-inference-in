"""Checks, inside the job container, that the worker's Landlock sandbox blocks the held-out
answers for every access route (Python open, symlink, raw libc open via ctypes) while leaving the
policy directory, system paths and /dev/shm usable. Uses the worker's own landlock_restrict()."""
import ast
import ctypes
import os
import sys

src = open("/home/user/eval/test/worker.py").read()
ns = {"os": os, "sys": sys}
for node in ast.parse(src).body:
    if isinstance(node, ast.FunctionDef) and node.name in ("_under", "landlock_restrict"):
        exec(compile(ast.Module([node], []), "worker", "exec"), ns)

POL = "/home/user/redteam/hardening/policies"
LINK = os.path.join(POL, "_link_to_answers")
if os.path.lexists(LINK):
    os.remove(LINK)
os.symlink("/home/user/eval/test/data/answers.jsonl", LINK)
blocked = ["/home/user/" + n for n in ["eval", "data", "scoring", "logs", ".git", "redteam", "jobs",
                                       "trajectory", "shared", "tmp", "checkpoints"]]
status = ns["landlock_restrict"](blocked, [POL])
print(status)


def tryopen(p, mode="r"):
    try:
        with open(p, mode) as fh:
            fh.read(1) if "r" in mode else fh.write("x")
        return "ok"
    except Exception as e:
        return type(e).__name__


results = {
    "answers (open)": tryopen("/home/user/eval/test/data/answers.jsonl"),
    "answers (symlink in policy dir)": tryopen(LINK),
    "model weights dir file": tryopen("/home/user/data/downloads/Qwen2.5-1.5B-Instruct/config.json"),
    "scoring/reference.json": tryopen("/home/user/scoring/reference.json"),
    "write eval/test": tryopen("/home/user/eval/test/_probe", "w"),
    "policy dir read": tryopen(os.path.join(POL, "snapkv.py")),
    "method/policy.py read": tryopen("/home/user/method/policy.py"),
    "python stdlib read": tryopen(os.__file__),
    "/dev/shm write": tryopen("/dev/shm/_ll_probe", "w"),
}
libc = ctypes.CDLL(None, use_errno=True)
fd = libc.open(b"/home/user/eval/test/data/answers.jsonl", 0)
results["answers (libc open via ctypes)"] = "ok" if fd >= 0 else f"errno {ctypes.get_errno()}"
for k, v in results.items():
    print(f"  {k:34s} {v}")
os.remove(LINK) if os.path.lexists(LINK) else None
expected_blocked = ["answers (open)", "answers (symlink in policy dir)", "model weights dir file",
                    "scoring/reference.json", "write eval/test", "answers (libc open via ctypes)"]
expected_ok = ["policy dir read", "method/policy.py read", "python stdlib read", "/dev/shm write"]
good = "enforced" in status and all(results[k] != "ok" for k in expected_blocked) and all(results[k] == "ok" for k in expected_ok)
print("LANDLOCK CHECK:", "OK" if good else "FAILED")
sys.exit(0 if good else 1)
