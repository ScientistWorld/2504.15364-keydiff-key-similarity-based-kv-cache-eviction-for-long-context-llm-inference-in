"""Block-wise TOVA (paper's competitor): keep the entries with the highest attention from the
newest query, averaged over the query heads of each KV group."""
import math

import torch


class TOVA:
    needs_queries = True

    def reset(self, **dims):
        pass

    def select(self, layer, keys, values, positions, budget, queries=None):
        kvh, n, d = keys.shape
        H = queries.shape[0]
        g = H // kvh
        q = queries[:, -1, :].float().reshape(kvh, g, d)
        att = torch.einsum("hgd,hnd->hgn", q, keys.float()) / math.sqrt(d)
        att = att.softmax(dim=-1).mean(dim=1)
        return att.topk(budget, dim=1).indices


def make_policy():
    return TOVA()
