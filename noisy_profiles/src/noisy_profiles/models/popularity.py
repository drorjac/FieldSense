"""Popularity baselines: all-time counts, and counts over a recent window."""

from __future__ import annotations

import numpy as np

from .base import Context, Recommender, popularity_scores


class Popularity(Recommender):
    def __init__(self, window_days: float | None = None):
        self.window = window_days
        self.name = "pop" if window_days is None else f"pop_recent{int(window_days)}d"

    def score(self, users: np.ndarray, ctx: Context) -> np.ndarray:
        s = popularity_scores(ctx.events, ctx.ds.n_items, ctx.t_now, self.window)
        return np.tile(s, (len(users), 1))
