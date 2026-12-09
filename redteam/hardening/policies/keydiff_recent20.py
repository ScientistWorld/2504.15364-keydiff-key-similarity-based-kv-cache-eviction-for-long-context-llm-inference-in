"""KEYDIFF with a sliding window (paper Section 3.2 / Table 14): 20% of the budget keeps the
most recent entries, the rest is filled by KEYDIFF (lowest cosine similarity to the mean key)."""
import torch
import torch.nn.functional as F


class KeyDiffRecent:
    needs_queries = False

    def __init__(self, frac=0.2):
        self.frac = frac

    def reset(self, **dims):
        pass

    def select(self, layer, keys, values, positions, budget, queries=None):
        kvh, n, d = keys.shape
        w = int(self.frac * budget)
        k = keys.float()
        score = F.cosine_similarity(k, k.mean(dim=1, keepdim=True), dim=-1)
        if w > 0:
            score[:, n - w:] = float("-inf")  # recent entries (cache is in chronological order)
        return torch.topk(score, k=budget, dim=1, largest=False).indices


def make_policy():
    return KeyDiffRecent()
