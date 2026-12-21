"""Item text embeddings, long-term user profiles built from them, and a hybrid with SASRec.

Text embeddings: TF-IDF over item text (title + genres for MovieLens; generated words for synthetic
data), reduced with truncated SVD to 64 dimensions (latent semantic analysis), L2-normalised. A
deliberate simplification instead of a neural sentence encoder: it keeps the dependency list to
scikit-learn and runs in seconds. Every item has a vector from day one, including new items with
no interactions, which is what cold start needs.

Long-term profile: a weighted mean of the embeddings of the items in a user's history. Weighting
variants, used to test denoising:

* uniform       every event counts the same
* decay         exponential time decay, half-life `half_life` days
* signal        weight = engagement signal (dwell / rating), floor 0.05
* decay_signal  both
* robust        decay_signal, then events whose item is far from the provisional profile
                (cosine < trim) are dropped and the profile is recomputed (outlier rejection)
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from ..data import Dataset
from .base import Context, Recommender, popularity_scores

WEIGHTINGS = ("uniform", "decay", "signal", "decay_signal", "robust")


def item_embeddings(ds: Dataset, dim: int = 64, seed: int = 0) -> np.ndarray:
    tf = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b", min_df=1, sublinear_tf=True).fit_transform(ds.items.text)
    k = min(dim, tf.shape[1] - 1)
    x = TruncatedSVD(k, random_state=seed).fit_transform(tf)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def event_weights(h: pd.DataFrame, t_now: float, weighting: str, half_life: float) -> np.ndarray:
    w = np.ones(len(h))
    if weighting in ("decay", "decay_signal", "robust"):
        w = w * 0.5 ** ((t_now - h.ts.to_numpy()) / half_life)
    if weighting in ("signal", "decay_signal", "robust"):
        w = w * np.maximum(h.signal.to_numpy(), 0.05)
    return w


def profile(h: pd.DataFrame, emb: np.ndarray, t_now: float, weighting: str = "decay_signal",
            half_life: float = 60.0, trim: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """Return (profile vector, final per-event weights). Zero vector for an empty history."""
    if weighting not in WEIGHTINGS:
        raise ValueError(f"unknown weighting {weighting!r}")
    if len(h) == 0:
        return np.zeros(emb.shape[1]), np.zeros(0)
    x = emb[h.item.to_numpy()]
    w = event_weights(h, t_now, weighting, half_life)
    p = (w[:, None] * x).sum(0)
    if weighting == "robust" and len(h) >= 4:
        pn = p / max(np.linalg.norm(p), 1e-12)
        keep = x @ pn >= trim
        if keep.sum() >= 2:
            w = w * keep
            p = (w[:, None] * x).sum(0)
    return p / max(np.linalg.norm(p), 1e-12), w


class TextProfile(Recommender):
    def __init__(self, weighting: str = "decay_signal", half_life: float = 60.0, dim: int = 64, seed: int = 0):
        self.weighting, self.half_life, self.dim, self.seed = weighting, half_life, dim, seed
        self.name = f"text_profile_{weighting}"

    def fit(self, ds: Dataset, train: pd.DataFrame, val: Any | None = None) -> None:
        self.emb = item_embeddings(ds, self.dim, self.seed)  # uses item text only, never interactions

    def score(self, users: np.ndarray, ctx: Context) -> np.ndarray:
        pop = popularity_scores(ctx.events, ctx.ds.n_items, ctx.t_now)
        out = np.empty((len(users), ctx.ds.n_items))
        for r, u in enumerate(users):
            h = ctx.history(int(u))
            if len(h) == 0:
                out[r] = pop / pop.max()
                continue
            p, _ = profile(h, self.emb, ctx.t_now, self.weighting, self.half_life)
            out[r] = self.emb @ p
        return out


def _z(s: np.ndarray) -> np.ndarray:
    return (s - s.mean(1, keepdims=True)) / (s.std(1, keepdims=True) + 1e-9)


class Hybrid(Recommender):
    """z(collaborative score) + lam * z(text-profile score), per user. lam picked on validation."""

    def __init__(self, cf: Recommender, text: TextProfile, lams: tuple[float, ...] = (0.0, 0.1, 0.25, 0.5, 1.0)):
        self.cf, self.text, self.lams = cf, text, lams
        self.lam = 0.0
        self.name = f"hybrid_{cf.name}+text"

    def fit(self, ds: Dataset, train: pd.DataFrame, val: Any | None = None) -> None:
        # components are fitted by the caller and shared; only lam is tuned here
        if val is None:
            return
        best = -1.0
        for lam in self.lams:
            self.lam = lam
            m = float(val(self))
            if m > best:
                best, best_lam = m, lam
        self.lam = best_lam
        self.best_val = best

    def score(self, users: np.ndarray, ctx: Context) -> np.ndarray:
        s = _z(self.cf.score(users, ctx))
        return s + self.lam * _z(self.text.score(users, ctx)) if self.lam else s
