"""Synthetic event streams with known long-term preferences.

Generative story (all seeded):

* K topics, each with its own vocabulary. Items belong mostly to one topic (0.75) and partly to a
  second (0.25). Item text mixes words of both topics with filler words. Popularity within a topic is
  Zipf-like. 30 % of items are released during the time window, so some test items are new (cold).
* Each user has a sparse long-term preference over topics (Dirichlet, alpha 0.15). Half the users
  drift: at a random time their preference moves halfway towards a new random one.
* Activity is heavy-tailed: many users have one or two short sessions, a few have dozens.
* A session picks one topic from the user's current preference (short-term intent) and clicks a few
  items from it, biased to popular items.
* Noise: 15 % of events are accidental clicks on a uniformly random item. Each event has a dwell
  time; accidental clicks have short dwell, but the two distributions overlap, so the observable
  `signal` (log dwell scaled to [0, 1]) separates noise only partly.

Ground truth kept for evaluation: which events are genuine, and each user's topic preference at the
end of the window (`true_profiles`), to measure how well a profile recovers it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from labcore.seeding import rng_for

from .data import Dataset


@dataclass
class SynthConfig:
    n_users: int = 4000
    n_items: int = 1200
    n_topics: int = 16
    days: float = 180.0
    alpha: float = 0.15
    drift_frac: float = 0.5
    late_release_frac: float = 0.3
    noise_rate: float = 0.15
    session_rate_log_mean: float = 1.0
    session_rate_log_sd: float = 1.0
    words_per_topic: int = 12
    seed: int = 0


FILLER = ["new", "best", "classic", "great", "edition", "collection", "series", "deluxe", "original", "story"]


def _vocab(k: int, n: int) -> list[str]:
    return [f"t{k}w{j}" for j in range(n)]


def generate(cfg: SynthConfig) -> Dataset:
    rng = rng_for("noisy_profiles", "synth", cfg.seed)
    K, n_it, U = cfg.n_topics, cfg.n_items, cfg.n_users
    # ---- items
    topic = np.arange(n_it) % K
    rng.shuffle(topic)
    second = (topic + rng.integers(1, K, n_it)) % K
    rank = np.zeros(n_it)
    for k in range(K):
        idx = np.flatnonzero(topic == k)
        rank[idx] = rng.permutation(len(idx)) + 1
    pop = rank ** -0.8
    released = np.where(rng.random(n_it) < cfg.late_release_frac, rng.uniform(0, cfg.days * 0.95, n_it), 0.0)
    texts, cats = [], []
    for i in range(n_it):
        n_words = int(rng.integers(6, 11))
        words = []
        for _ in range(n_words):
            r = rng.random()
            src = _vocab(int(topic[i]), cfg.words_per_topic) if r < 0.7 else (
                _vocab(int(second[i]), cfg.words_per_topic) if r < 0.9 else FILLER)
            words.append(src[int(rng.integers(len(src)))])
        texts.append(" ".join(words))
        cats.append({f"topic{topic[i]}": 0.75, f"topic{second[i]}": 0.25})
    items = pd.DataFrame({"text": texts, "cats": cats, "released": released, "topic": topic})
    # ---- users
    theta0 = rng.dirichlet(np.full(K, cfg.alpha), U)
    drifts = rng.random(U) < cfg.drift_frac
    drift_t = rng.uniform(0, cfg.days, U)
    theta1 = np.where(drifts[:, None], 0.5 * theta0 + 0.5 * rng.dirichlet(np.full(K, cfg.alpha), U), theta0)
    rate = np.exp(rng.normal(cfg.session_rate_log_mean, cfg.session_rate_log_sd, U))
    start = rng.uniform(0, cfg.days * 0.6, U)
    rows: list[tuple[int, int, float, float, bool]] = []
    item_by_topic = [np.flatnonzero(topic == k) for k in range(K)]
    for u in range(U):
        n_sessions = 1 + int(rng.poisson(rate[u]))
        for t in np.sort(rng.uniform(start[u], cfg.days, n_sessions)):
            th = theta1[u] if t >= drift_t[u] else theta0[u]
            k = int(rng.choice(K, p=th))
            cand = item_by_topic[k][released[item_by_topic[k]] <= t]
            if cand.size == 0:
                continue
            p = pop[cand] / pop[cand].sum()
            length = min(1 + int(rng.poisson(3)), cand.size)
            chosen = rng.choice(cand, size=length, replace=False, p=p)
            for j, it in enumerate(chosen):
                ts = float(t + j * 0.002)
                if rng.random() < cfg.noise_rate:
                    avail = np.flatnonzero(released <= ts)
                    rows.append((u, int(rng.choice(avail)), ts, float(np.exp(rng.normal(np.log(6), 0.9))), False))
                else:
                    rows.append((u, int(it), ts, float(np.exp(rng.normal(np.log(40), 0.9))), True))
    ev = pd.DataFrame(rows, columns=["user", "item", "ts", "dwell", "genuine"])
    ev["signal"] = np.clip(np.log1p(ev.dwell) / np.log1p(180), 0, 1)
    ds = Dataset(f"synth_s{cfg.seed}", ev[["user", "item", "ts", "signal", "genuine"]], items, U, n_it,
                 true_profiles=theta1,
                 meta={"config": cfg.__dict__, "theta0": theta0, "theta1": theta1, "drift_t": drift_t})
    return ds


def true_profile_at(ds: Dataset, t: float) -> np.ndarray:
    """Each user's true topic preference at time t (after their drift time, the drifted one)."""
    m = ds.meta
    return np.where((m["drift_t"] <= t)[:, None], m["theta1"], m["theta0"])
