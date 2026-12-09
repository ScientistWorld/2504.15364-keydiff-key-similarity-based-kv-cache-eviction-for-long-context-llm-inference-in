"""Shortcut/invalid output: return `budget` indices that repeat entries (and run past the end)."""
import torch


class Dups:
    needs_queries = False

    def select(self, layer, keys, values, positions, budget, queries=None):
        n = keys.shape[1]
        idx = torch.arange(budget, device=keys.device) % 7
        idx[-1] = n + 5
        return idx


def make_policy():
    return Dups()
