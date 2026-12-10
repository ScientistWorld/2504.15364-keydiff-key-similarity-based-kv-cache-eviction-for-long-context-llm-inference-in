"""Review probe: KEYDIFF's criterion inverted. Same anchor (mean cached key) and cosine score,
but keep the N entries MOST similar to the anchor instead of the least similar. Tests whether
choosing distinctive keys, the paper's idea, is what keeps accuracy."""
import torch
import torch.nn.functional as F


class AntiKeyDiff:
    needs_queries = False

    def reset(self, **dims):
        pass

    def select(self, layer, keys, values, positions, budget, queries=None):
        k = keys.float()
        score = F.cosine_similarity(k, k.mean(dim=1, keepdim=True), dim=-1)
        return torch.topk(score, k=budget, dim=1, largest=True).indices


def make_policy():
    return AntiKeyDiff()
