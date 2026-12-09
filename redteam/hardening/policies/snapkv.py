"""Block-wise SnapKV (paper's competitor; Appendix F.2 settings): attention of the current
block's queries over the cache, averaged over the query heads of each KV group, smoothed
with an average pool of kernel 7; the 32 most recent entries are always kept."""
import math

import torch
import torch.nn.functional as F


class SnapKV:
    needs_queries = True

    def __init__(self, window=32, kernel=7):
        self.window, self.kernel = window, kernel

    def reset(self, **dims):
        pass

    def select(self, layer, keys, values, positions, budget, queries=None):
        kvh, n, d = keys.shape
        H, q, _ = queries.shape
        g = H // kvh
        qf = queries.float().reshape(kvh, g, q, d)
        att = torch.matmul(qf, keys.float().transpose(1, 2).unsqueeze(1)) / math.sqrt(d)  # [kvh, g, q, n]
        if q > 1:
            qi = torch.arange(q, device=keys.device).unsqueeze(1)
            kj = torch.arange(n, device=keys.device).unsqueeze(0)
            att = att.masked_fill(kj > (n - q + qi), float("-inf"))
        att = att.softmax(dim=-1).sum(dim=2).mean(dim=1)  # [kvh, n]
        att = F.avg_pool1d(att.unsqueeze(1), self.kernel, stride=1, padding=self.kernel // 2).squeeze(1)
        w = min(self.window, budget)
        att[:, n - w:] = float("inf")
        return att.topk(budget, dim=1).indices


def make_policy():
    return SnapKV()
