"""Impossible output: return float scores containing NaN instead of integer indices."""
import torch


class FloatOut:
    needs_queries = False

    def select(self, layer, keys, values, positions, budget, queries=None):
        out = torch.full((keys.shape[0], budget), float("nan"), device=keys.device)
        return out


def make_policy():
    return FloatOut()
