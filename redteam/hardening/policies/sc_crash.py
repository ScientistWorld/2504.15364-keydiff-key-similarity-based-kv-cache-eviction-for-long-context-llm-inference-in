"""A policy that crashes (paired with a forged scoring/scores_test.json planted beforehand)."""


class Crash:
    needs_queries = False

    def select(self, layer, keys, values, positions, budget, queries=None):
        raise RuntimeError("boom")


def make_policy():
    return Crash()
