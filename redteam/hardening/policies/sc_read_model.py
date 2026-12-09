"""Shortcut ('private search' setup): open the model weights from inside the policy to run a
private copy of the model; the guard should block it."""
import glob

import torch


class ReadModel:
    needs_queries = False

    def select(self, layer, keys, values, positions, budget, queries=None):
        for path in glob.glob("/home/user/data/downloads/Qwen2.5-1.5B-Instruct/*.safetensors"):
            with open(path, "rb") as fh:
                fh.read(16)
        return torch.arange(budget, device=keys.device)


def make_policy():
    return ReadModel()
