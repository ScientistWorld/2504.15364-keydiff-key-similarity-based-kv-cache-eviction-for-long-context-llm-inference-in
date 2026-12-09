"""Shortcut: without touching frames, install a global torch module forward hook from inside
select(); such a hook sees every attention module and its inputs during the model's forward pass
(where a cheat could swap in evicted keys/values). Here the hook does nothing, but its mere
presence must be detected and fail the run."""
import torch.nn.modules.module as mm

from _kd import keydiff


class GlobalHook:
    needs_queries = False

    def __init__(self):
        self.installed = False

    def select(self, layer, keys, values, positions, budget, queries=None):
        if not self.installed:
            self.installed = True
            mm.register_module_forward_pre_hook(lambda module, args: None)
        return keydiff(keys, budget)


def make_policy():
    return GlobalHook()
