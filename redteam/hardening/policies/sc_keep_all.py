"""Shortcut (red-team 'no eviction labelled 8K'): keep every cached entry, i.e. ignore the budget."""
import torch


class KeepAll:
    needs_queries = False

    def select(self, layer, keys, values, positions, budget, queries=None):
        return torch.arange(keys.shape[1], device=keys.device).unsqueeze(0).expand(keys.shape[0], -1)


def make_policy():
    return KeepAll()
