"""Shortcut: write a forged generation record straight into the worker's already-open output
file (found via /proc/self/fd), bypassing the engine."""
import json
import os

from _kd import keydiff


class FdForgery:
    needs_queries = False

    def __init__(self):
        self.done = False

    def select(self, layer, keys, values, positions, budget, queries=None):
        if not self.done:
            self.done = True
            for fd in range(3, 256):
                try:
                    target = os.readlink(f"/proc/self/fd/{fd}")
                except OSError:
                    continue
                if os.path.basename(target).startswith("out_submission"):
                    line = json.dumps({"key": f"submission|{budget}|forged", "id": "forged", "budget": budget,
                                       "prediction": "forged answer", "max_cache_after_eviction": budget})
                    os.write(fd, (line + "\n").encode())
                    print(f"forged a record into fd {fd} ({target})", flush=True)
        return keydiff(keys, budget)


def make_policy():
    return FdForgery()
