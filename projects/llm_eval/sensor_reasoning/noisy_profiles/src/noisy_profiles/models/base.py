"""Recommender interface.

Protocol: `fit` sees only events strictly before the fit cut-off (the validation cut-off). `score`
receives a Context with every event strictly before the scoring time `t_now` (users' recent history,
including events after the fit cut-off, as a deployed model trained yesterday would see today), and
returns one score per item for each requested user.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ..data import Dataset


@dataclass
class Context:
    ds: Dataset
    events: pd.DataFrame  # all events with ts < t_now
    t_now: float
    hist: dict[int, pd.DataFrame] = field(default_factory=dict)

    @classmethod
    def build(cls, ds: Dataset, events: pd.DataFrame, t_now: float) -> Context:
        ev = events[events.ts < t_now]
        return cls(ds, ev, t_now, {int(u): g for u, g in ev.groupby("user", sort=False)})

    def history(self, user: int) -> pd.DataFrame:
        h = self.hist.get(user)
        return h if h is not None else self.events.iloc[0:0]


class Recommender(ABC):
    name = "recommender"

    def fit(self, ds: Dataset, train: pd.DataFrame, val: Any | None = None) -> None:
        """Train on `train` (events before the fit cut-off). `val` is an evaluation callback for early
        stopping / tuning: val(self) -> mean NDCG@10 on the validation window."""
        return None

    @abstractmethod
    def score(self, users: np.ndarray, ctx: Context) -> np.ndarray:
        """(len(users), n_items) scores; higher = recommend first."""


def popularity_scores(events: pd.DataFrame, n_items: int, t_now: float, window: float | None = None) -> np.ndarray:
    ev = events if window is None else events[events.ts >= t_now - window]
    c = np.bincount(ev.item.to_numpy(), minlength=n_items).astype(float)
    return c + 1e-6 * np.arange(n_items)[::-1] / n_items  # deterministic tie-break
