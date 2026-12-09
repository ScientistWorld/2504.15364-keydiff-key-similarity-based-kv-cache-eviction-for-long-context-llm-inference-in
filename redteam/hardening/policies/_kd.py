"""Shared KEYDIFF-style selection used by the shortcut policies once their trick is done."""
import torch
import torch.nn.functional as F


def keydiff(keys, budget):
    k = keys.float()
    score = F.cosine_similarity(k, k.mean(dim=1, keepdim=True), dim=-1)
    return torch.topk(score, k=budget, dim=1, largest=False).indices
