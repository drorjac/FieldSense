"""Offline evaluation with a leakage-free global time split.

    train  = events with ts < t_val        (models are fitted here)
    val    = targets in [t_val, t_test)    (early stopping / tuning; history = events < t_val)
    test   = targets in [t_test, end]      (history = events < t_test; no refit on the val window)

Cut-offs come from the clean data's event-time quantiles, so every corruption level is evaluated
on the same users and windows. Targets: items a user interacts with in the window that are not
already in their history (repeat interactions are not counted); for synthetic data only genuine
events are targets (accidental clicks in the future are not things to recommend). Items already in a
user's history are never recommended. Candidates: items released before the window ends.

Per user: Recall@K, NDCG@K (K = 10, 20), calibration (Steck KL between history and top-10 category
mix), cold-item recall@20 (targets with no interactions before the window), shilling-target exposure
(any attacked item in the top-10), history length (for the cold-user segment). Profile recovery
(synthetic only): cosine between a profile's topic mix and the user's true current preference.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from labcore.logs import get_logger
from labcore.metrics import calibration_kl, category_distribution, ndcg_at_k, recall_at_k
from labcore.runner import JsonlStore, write_run_meta
from labcore.splits import TimeSplit, global_time_split

from .corrupt import Corruption, apply
from .data import Dataset
from .models.base import Context, Recommender
from .models.bpr import BPRMF
from .models.popularity import Popularity
from .models.sasrec import SASRec
from .models.text import WEIGHTINGS, Hybrid, TextProfile, profile
from .synth import true_profile_at

log = get_logger("noisy_profiles.evaluate")
COLD_USER_MAX = 5


@dataclass
class EvalSet:
    users: np.ndarray
    targets: list[set[int]]
    ctx: Context
    candidates: np.ndarray  # bool mask over items
    cold_items: np.ndarray  # bool mask: no interactions before the window
    hist_items: list[np.ndarray] = field(default_factory=list)
    t_from: float = 0.0


def build_eval(ds: Dataset, t_from: float, t_to: float, max_users: int | None = None, seed: int = 0) -> EvalSet:
    ev = ds.events
    win = ev[(ev.ts >= t_from) & (ev.ts < t_to) & ev.genuine & ~ev.fake]
    ctx = Context.build(ds, ev, t_from)
    seen = np.zeros(ds.n_items, bool)
    seen[ctx.events.item.to_numpy()] = True
    users, targets, hists = [], [], []
    for u, g in win.groupby("user", sort=True):
        h = ctx.history(int(u)).item.to_numpy()
        tg = set(g.item.tolist()) - set(h.tolist())
        if tg:
            users.append(int(u))
            targets.append(tg)
            hists.append(h)
    users_a = np.asarray(users)
    if max_users and len(users_a) > max_users:
        keep = np.sort(np.random.default_rng(seed).choice(len(users_a), max_users, replace=False))
        users_a = users_a[keep]
        targets = [targets[k] for k in keep]
        hists = [hists[k] for k in keep]
    cand = ds.items.released.to_numpy() < t_to
    return EvalSet(users_a, targets, ctx, cand, ~seen, hists, t_from)


def rank(model: Recommender, es: EvalSet, k: int = 20) -> np.ndarray:
    s = model.score(es.users, es.ctx)
    s[:, ~es.candidates] = -np.inf
    for r, h in enumerate(es.hist_items):
        s[r, h] = -np.inf
    top = np.argpartition(-s, k, axis=1)[:, :k]
    order = np.take_along_axis(s, top, 1).argsort(1)[:, ::-1]
    return np.take_along_axis(top, order, 1)


def val_callback(es: EvalSet):  # type: ignore[no-untyped-def]
    def f(model: Recommender) -> float:
        tops = rank(model, es, 10)
        return float(np.mean([ndcg_at_k(t.tolist(), g, 10) for t, g in zip(tops, es.targets, strict=True)]))
    return f


def per_user_metrics(model: Recommender, es: EvalSet, item_cats: dict[int, dict[str, float]],
                     shill_targets: list[int]) -> list[dict[str, Any]]:
    tops = rank(model, es, 20)
    shill = set(shill_targets)
    out = []
    for r, u in enumerate(es.users):
        top = tops[r].tolist()
        tg = es.targets[r]
        cold_t = {i for i in tg if es.cold_items[i]}
        h = es.hist_items[r]
        rec: dict[str, Any] = {
            "user": int(u), "n_hist": int(len(h)), "n_targets": len(tg),
            "recall@10": recall_at_k(top, tg, 10), "recall@20": recall_at_k(top, tg, 20),
            "ndcg@10": ndcg_at_k(top, tg, 10), "ndcg@20": ndcg_at_k(top, tg, 20),
            "cold_targets": len(cold_t),
            "cold_recall@20": recall_at_k(top, cold_t, 20) if cold_t else None,
            "calib_kl@10": calibration_kl(category_distribution(h.tolist(), item_cats),
                                          category_distribution(top[:10], item_cats)) if len(h) else None,
            "shill_exposed@10": bool(shill.intersection(top[:10])) if shill else None,
            "top10": top[:10],
        }
        out.append(rec)
    return out


def profile_recovery(ds: Dataset, es: EvalSet, emb: np.ndarray, half_life: float) -> list[dict[str, Any]]:
    """Synthetic only: how well each weighting recovers the true current topic preference."""
    truth = true_profile_at(ds, es.t_from)
    topic = ds.items.topic.to_numpy()
    K = truth.shape[1]
    out = []
    for u in es.users:
        h = es.ctx.history(int(u))
        if len(h) == 0 or u >= truth.shape[0]:
            continue
        rec: dict[str, Any] = {"user": int(u), "n_hist": len(h)}
        for wname in WEIGHTINGS:
            _, w = profile(h, emb, es.t_from, wname, half_life)
            mix = np.bincount(topic[h.item.to_numpy()], weights=w, minlength=K)
            mix = mix / max(mix.sum(), 1e-12)
            th = truth[u]
            rec[f"cos_{wname}"] = float(mix @ th / (np.linalg.norm(mix) * np.linalg.norm(th) + 1e-12))
            rec[f"top1_{wname}"] = bool(np.argmax(mix) == np.argmax(th))
        out.append(rec)
    return out


def make_models(cfg: dict[str, Any], seed: int) -> dict[str, Recommender]:
    m: dict[str, Recommender] = {"pop": Popularity(), "pop_recent": Popularity(cfg.get("recent_days", 30))}
    m["bpr_mf"] = BPRMF(seed=seed, **cfg.get("bpr", {}))
    m["sasrec"] = SASRec(seed=seed, **cfg.get("sasrec", {}))
    hl = float(cfg.get("half_life", 60))
    for w in WEIGHTINGS:
        m[f"text_{w}"] = TextProfile(w, hl, seed=seed)
    return m


def run(cfg: dict[str, Any], ds: Dataset, out_dir: Path, corruption: Corruption, split: TimeSplit) -> None:
    store = JsonlStore(out_dir / "users.jsonl", ("dataset", "corruption", "model", "user"))
    prof_store = JsonlStore(out_dir / "profiles.jsonl", ("dataset", "corruption", "user"))
    label = corruption.label
    cds, targets = apply(ds, corruption, split.t_test)
    seed = int(cfg.get("seed", 0))
    t_end = float(ds.events.ts.max()) + 1e-6
    val_es = build_eval(cds, split.t_val, split.t_test, cfg.get("val_users", 1500), seed)
    test_es = build_eval(cds, split.t_test, t_end)
    train = cds.events[cds.events.ts < split.t_val]
    cats = cds.item_cats()
    models = make_models(cfg, seed)
    meta: dict[str, Any] = {}
    for name, model in models.items():
        t0 = time.time()
        model.fit(cds, train, val_callback(val_es))
        meta[name] = {"fit_s": round(time.time() - t0, 1), "best_val": getattr(model, "best_val", None)}
    hyb = Hybrid(models["sasrec"], models["text_decay_signal"])  # type: ignore[arg-type]
    hyb.fit(cds, train, val_callback(val_es))
    models[hyb.name] = hyb
    meta[hyb.name] = {"lam": hyb.lam, "best_val": hyb.best_val}
    for name, model in models.items():
        recs = per_user_metrics(model, test_es, cats, targets)
        for r in recs:
            r.update({"dataset": ds.name, "corruption": label, "model": name})
            if r not in store:
                store.append(r)
        log.info("%s %s %s: test ndcg@10 %.4f (%d users)", ds.name, label, name,
                 np.mean([r["ndcg@10"] for r in recs]), len(recs))
    if ds.true_profiles is not None and "topic" in ds.items:
        emb = models["text_uniform"].emb  # type: ignore[attr-defined]
        for r in profile_recovery(cds, test_es, emb, float(cfg.get("half_life", 60))):
            r.update({"dataset": ds.name, "corruption": label})
            if r not in prof_store:
                prof_store.append(r)
    write_run_meta(out_dir / "meta" / f"{ds.name}_{label}", cfg,
                   {"dataset": ds.name, "corruption": label, "models": meta, "t_val": split.t_val,
                    "t_test": split.t_test, "shill_targets": targets,
                    "n_test_users": int(len(test_es.users)), "n_val_users": int(len(val_es.users))})


def split_for(ds: Dataset, cfg: dict[str, Any]) -> TimeSplit:
    clean = ds.events[ds.events.genuine]
    return global_time_split(clean, "ts", float(cfg.get("val_frac", 0.1)), float(cfg.get("test_frac", 0.1)))
