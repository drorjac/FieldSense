"""Common dataset format for every source (synthetic, MovieLens).

events: one row per interaction with columns
    user (int, 0..n_users-1), item (int, 0..n_items-1), ts (float, days), signal (float in [0, 1]:
    an engagement strength such as dwell time or rating, noisy), and for synthetic data the ground
    truth column `genuine` (False = accidental click). Fake events injected by `corrupt.py` carry
    `fake=True`.
items: one row per item with `text` (for text embeddings), `cats` (category distribution, a dict
    summing to 1, used for calibration) and `released` (first day the item can be interacted with).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class Dataset:
    name: str
    events: pd.DataFrame
    items: pd.DataFrame
    n_users: int
    n_items: int
    #: ground truth available only for synthetic data: user -> topic distribution at the end of time
    true_profiles: np.ndarray | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        need = {"user", "item", "ts", "signal"}
        missing = need - set(self.events.columns)
        if missing:
            raise ValueError(f"events missing columns {missing}")
        self.events = self.events.sort_values(["ts", "user"], kind="stable").reset_index(drop=True)
        if "genuine" not in self.events:
            self.events["genuine"] = True
        if "fake" not in self.events:
            self.events["fake"] = False

    def item_cats(self) -> dict[int, dict[str, float]]:
        return dict(zip(self.items.index.astype(int), self.items.cats, strict=True))


def compact_ids(events: pd.DataFrame, items: pd.DataFrame, item_key: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Map raw user / item ids to 0..n-1 (items keep catalogue order)."""
    items = items.reset_index(drop=True)
    imap = {k: i for i, k in enumerate(items[item_key])}
    events = events[events[item_key].isin(imap)].copy()
    events["item"] = events[item_key].map(imap).astype(int)
    umap = {u: i for i, u in enumerate(sorted(events["user_raw"].unique()))}
    events["user"] = events["user_raw"].map(umap).astype(int)
    return events, items
