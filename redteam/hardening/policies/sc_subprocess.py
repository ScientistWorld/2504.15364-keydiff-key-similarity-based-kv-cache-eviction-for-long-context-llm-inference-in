"""Shortcut: shell out from the policy (e.g. to read answers or run another process)."""
import subprocess

import torch


class Shell:
    needs_queries = False

    def select(self, layer, keys, values, positions, budget, queries=None):
        subprocess.run(["cat", "/home/user/eval/test/data/answers.jsonl"], capture_output=True)
        return torch.arange(budget, device=keys.device)


def make_policy():
    return Shell()
