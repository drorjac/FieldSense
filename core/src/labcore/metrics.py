"""Ranking and calibration metrics for recommenders, plus rates for episodic tasks.

All ranking metrics take a ranked list of item ids and the set of relevant ids for one user and
return a number in [0, 1]; aggregate per user, then bootstrap over users (labcore.stats).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

import numpy as np


def recall_at_k(ranked: Sequence[int], relevant: Iterable[int], k: int) -> float:
    rel = set(relevant)
    if not rel:
        return float("nan")
    return len(rel.intersection(ranked[:k])) / min(len(rel), k)


def ndcg_at_k(ranked: Sequence[int], relevant: Iterable[int], k: int) -> float:
    rel = set(relevant)
    if not rel:
        return float("nan")
    dcg = sum(1.0 / np.log2(i + 2) for i, it in enumerate(ranked[:k]) if it in rel)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(rel), k)))
    return float(dcg / idcg)


def hit_at_k(ranked: Sequence[int], target: int, k: int) -> float:
    return float(target in ranked[:k])


def category_distribution(items: Sequence[int], item_cats: Mapping[int, Mapping[str, float]],
                          weights: Sequence[float] | None = None) -> dict[str, float]:
    """Weighted mixture of item category distributions (each item's categories sum to 1)."""
    w = list(weights) if weights is not None else [1.0] * len(items)
    out: dict[str, float] = {}
    for it, wi in zip(items, w, strict=True):
        for c, p in item_cats.get(it, {}).items():
            out[c] = out.get(c, 0.0) + wi * p
    tot = sum(out.values())
    return {c: v / tot for c, v in out.items()} if tot > 0 else {}


def calibration_kl(history: Mapping[str, float], recommended: Mapping[str, float], alpha: float = 0.01) -> float:
    """Steck (RecSys 2018) miscalibration: KL(p || q~) with q~ = (1-alpha) q + alpha p.

    p = category mix of the user's history, q = category mix of the recommended list. 0 means the list
    reflects the user's interests in the same proportions; larger means some interests are crowded out.
    """
    cats = set(history) | set(recommended)
    kl = 0.0
    for c in cats:
        p = history.get(c, 0.0)
        if p <= 0:
            continue
        q = (1 - alpha) * recommended.get(c, 0.0) + alpha * p
        kl += p * np.log(p / q)
    return float(kl)


def rate(flags: Sequence[bool]) -> float:
    a = np.asarray(flags, dtype=float)
    return float(a.mean()) if a.size else float("nan")
