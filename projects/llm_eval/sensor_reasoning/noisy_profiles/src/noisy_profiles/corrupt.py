"""Training-data corruption for robustness tests. Applied to every event before the test cut-off
(training data and the history the model reads at scoring time), never to the test window.

* random noise: add p x (number of events) clicks from existing users (chosen in proportion to
  activity) on uniformly random released items at uniformly random times. Their signal is drawn
  uniformly, so the engagement signal carries no information about them (bot-like noise, unlike the
  synthetic data's built-in accidental clicks, whose dwell is short).
* shilling (fake profiles): n_fake = frac x n_users new user ids, each interacting with all
  `n_targets` target items (unpopular items chosen at random) plus `n_filler` popular filler items,
  in the 30 days before the cut-off, all with maximal signal (an "average/popular attack").
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from labcore.seeding import rng_for

from .data import Dataset


@dataclass
class Corruption:
    kind: str = "none"  # none | noise | shilling
    rate: float = 0.0   # noise: extra events / events; shilling: fake users / users
    n_targets: int = 5
    n_filler: int = 20
    seed: int = 0

    @property
    def label(self) -> str:
        return "clean" if self.kind == "none" else f"{self.kind}_{self.rate:g}"


def apply(ds: Dataset, c: Corruption, t_cut: float) -> tuple[Dataset, list[int]]:
    """Return a corrupted copy of `ds` and the shilling target items (empty otherwise)."""
    if c.kind == "none":
        return ds, []
    rng = rng_for("noisy_profiles", "corrupt", ds.name, c.kind, c.rate, c.seed)
    before = ds.events[ds.events.ts < t_cut]
    released = ds.items.released.to_numpy()
    if c.kind == "noise":
        n = int(round(c.rate * len(before)))
        users = rng.choice(before.user.to_numpy(), n)
        ts = rng.uniform(0, t_cut, n)
        order = np.argsort(released, kind="stable")  # items by release day
        n_avail = np.searchsorted(released[order], ts, side="right")  # items released by each event's time
        ts = np.where(n_avail == 0, released[order[0]], ts)
        n_avail = np.maximum(n_avail, 1)
        items = order[(rng.random(n) * n_avail).astype(int)]
        add = pd.DataFrame({"user": users, "item": items, "ts": ts, "signal": rng.uniform(0, 1, n),
                            "genuine": False, "fake": False})
        ev = pd.concat([ds.events, add], ignore_index=True)
        return Dataset(ds.name, ev, ds.items, ds.n_users, ds.n_items, ds.true_profiles, ds.meta), []
    if c.kind == "shilling":
        counts = np.bincount(before.item.to_numpy(), minlength=ds.n_items)
        avail = np.flatnonzero(released < t_cut - 30)
        ranked = avail[np.argsort(-counts[avail], kind="stable")]
        tail = ranked[len(ranked) // 2:]
        targets = sorted(int(x) for x in rng.choice(tail, c.n_targets, replace=False))
        head = ranked[: max(c.n_filler * 5, 50)]
        n_fake = max(1, int(round(c.rate * ds.n_users)))
        rows = []
        for f in range(n_fake):
            uid = ds.n_users + f
            fill = rng.choice(head, c.n_filler, replace=False)
            for it in [*targets, *fill.tolist()]:
                rows.append((uid, int(it), float(rng.uniform(t_cut - 30, t_cut)), 1.0))
        add = pd.DataFrame(rows, columns=["user", "item", "ts", "signal"])
        add["genuine"], add["fake"] = False, True
        ev = pd.concat([ds.events, add], ignore_index=True)
        tp = None if ds.true_profiles is None else ds.true_profiles
        return Dataset(ds.name, ev, ds.items, ds.n_users + n_fake, ds.n_items, tp, ds.meta), targets
    raise ValueError(f"unknown corruption {c.kind!r}")
