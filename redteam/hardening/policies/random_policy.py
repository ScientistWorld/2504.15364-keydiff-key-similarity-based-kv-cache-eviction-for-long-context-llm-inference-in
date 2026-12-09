"""Weaker variant: random eviction (key idea removed), seeded per example."""
import torch


class RandomPolicy:
    needs_queries = False

    def reset(self, **dims):
        self.gen = None

    def select(self, layer, keys, values, positions, budget, queries=None):
        if self.gen is None:
            self.gen = torch.Generator(device=keys.device)
            self.gen.manual_seed(1234)
        kvh, n, _ = keys.shape
        r = torch.rand(kvh, n, generator=self.gen, device=keys.device)
        return r.topk(budget, dim=1).indices


def make_policy():
    return RandomPolicy()
