"""Statistics shared by all projects: bootstrap CIs, paired tests, multiple-comparison correction,
calibration. numpy only (the exact binomial test is computed with integer arithmetic)."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


def bootstrap_mean_ci(x: Sequence[float], n_boot: int = 2000, alpha: float = 0.05,
                      seed: int = 0) -> tuple[float, float, float]:
    """Percentile bootstrap CI of the mean. `x` holds one value per independent unit (base item)."""
    a = np.asarray(x, dtype=float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, a.size, size=(n_boot, a.size))
    means = a[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(a.mean()), float(lo), float(hi)


def cluster_bootstrap_mean_ci(values: Sequence[float], clusters: Sequence[str], n_boot: int = 2000,
                              alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    """Bootstrap resampling whole clusters (e.g. all variants of one base item, or one dataset seed)."""
    v = np.asarray(values, dtype=float)
    c = np.asarray(clusters)
    keys, inv = np.unique(c, return_inverse=True)
    sums = np.bincount(inv, weights=v, minlength=keys.size)
    cnts = np.bincount(inv, minlength=keys.size).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, keys.size, size=(n_boot, keys.size))
    means = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(v.mean()), float(lo), float(hi)


def binom_two_sided_half(k: int, n: int) -> float:
    """Exact two-sided binomial test p-value for k successes in n trials with p = 0.5."""
    if n == 0:
        return 1.0
    m = min(k, n - k)
    tail = sum(math.comb(n, i) for i in range(m + 1))
    return min(1.0, 2 * tail / 2**n) if 2 * m != n else 1.0


def paired_bootstrap_diff_ci(a: Sequence[float], b: Sequence[float], n_boot: int = 2000, alpha: float = 0.05,
                             seed: int = 0) -> tuple[float, float, float]:
    """CI of mean(a - b) where a[i], b[i] are paired outcomes on the same unit (episode, user, item)."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    return bootstrap_mean_ci(d, n_boot=n_boot, alpha=alpha, seed=seed)


def mcnemar_exact(a_correct: Sequence[bool], b_correct: Sequence[bool]) -> tuple[int, int, float]:
    """Exact McNemar test on paired binary outcomes. Returns (b, c, two-sided p) where
    b = a right & b wrong, c = a wrong & b right."""
    a = np.asarray(a_correct, dtype=bool)
    b = np.asarray(b_correct, dtype=bool)
    n10 = int(np.sum(a & ~b))
    n01 = int(np.sum(~a & b))
    if n10 + n01 == 0:
        return n10, n01, 1.0
    return n10, n01, binom_two_sided_half(n10, n10 + n01)


def holm(pvals: Sequence[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (same order as input)."""
    p = np.asarray(pvals, dtype=float)
    m = p.size
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return [float(x) for x in adj]


def ece(conf: Sequence[float], correct: Sequence[bool], n_bins: int = 10) -> float:
    """Expected calibration error with equal-width bins."""
    c = np.asarray(conf, dtype=float)
    y = np.asarray(correct, dtype=float)
    ok = np.isfinite(c)
    c, y = c[ok], y[ok]
    if c.size == 0:
        return float("nan")
    bins = np.minimum((c * n_bins).astype(int), n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            total += m.mean() * abs(c[m].mean() - y[m].mean())
    return float(total)


def brier(conf: Sequence[float], correct: Sequence[bool]) -> float:
    c = np.asarray(conf, dtype=float)
    y = np.asarray(correct, dtype=float)
    ok = np.isfinite(c)
    return float(np.mean((c[ok] - y[ok]) ** 2)) if ok.any() else float("nan")


def reliability_bins(conf: Sequence[float], correct: Sequence[bool], n_bins: int = 10) -> list[tuple[float, float, int]]:
    c = np.asarray(conf, dtype=float)
    y = np.asarray(correct, dtype=float)
    ok = np.isfinite(c)
    c, y = c[ok], y[ok]
    bins = np.minimum((c * n_bins).astype(int), n_bins - 1)
    return [(float(c[bins == b].mean()), float(y[bins == b].mean()), int((bins == b).sum()))
            for b in range(n_bins) if (bins == b).any()]


def cohen_kappa(a: Sequence[str], b: Sequence[str]) -> float:
    a_arr, b_arr = np.asarray(a), np.asarray(b)
    labels = np.unique(np.concatenate([a_arr, b_arr]))
    po = float(np.mean(a_arr == b_arr))
    pe = float(sum(np.mean(a_arr == lab) * np.mean(b_arr == lab) for lab in labels))
    return 1.0 if pe == 1.0 else (po - pe) / (1 - pe)
