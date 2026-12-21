"""Report: ranking quality, cold start, calibration, profile recovery and robustness, with CIs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from labcore.plotting import INK, INK2, SERIES, savefig, style_axes  # noqa: E402
from labcore.stats import bootstrap_mean_ci, holm, paired_bootstrap_diff_ci, paired_permutation_p  # noqa: E402

from .evaluate import COLD_USER_MAX  # noqa: E402
from .models.text import WEIGHTINGS  # noqa: E402

MODEL_ORDER = ["pop", "pop_recent", "bpr_mf", "sasrec", "text_uniform", "text_decay", "text_signal",
               "text_decay_signal", "text_robust", "hybrid_sasrec+text"]


def family(dataset: str) -> str:
    return "synthetic" if dataset.startswith("synth") else dataset


def ci_str(x: Any, n_boot: int, scale: float = 1.0, digits: int = 4) -> str:
    v = np.asarray(pd.Series(x).dropna(), dtype=float)
    if v.size == 0:
        return "–"
    m, lo, hi = bootstrap_mean_ci(v, n_boot=n_boot)
    return f"{scale * m:.{digits}f} [{scale * lo:.{digits}f}, {scale * hi:.{digits}f}]"


def models_in(df: pd.DataFrame) -> list[str]:
    present = set(df.model)
    return [m for m in MODEL_ORDER if m in present] + sorted(present - set(MODEL_ORDER))


def records_file(run_dir: Path, name: str) -> Path | None:
    """`<name>.jsonl`, or the gzipped copy that is committed for large runs (pandas reads both)."""
    for p in (run_dir / f"{name}.jsonl", run_dir / f"{name}.jsonl.gz"):
        if p.exists():
            return p
    return None


def fig_main(df: pd.DataFrame, path: Path, n_boot: int) -> None:
    clean = df[df.corruption == "clean"]
    fams = list(dict.fromkeys(clean.dataset.map(family)))
    models = models_in(clean)
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(models) + 1.6))
    for fi, fam in enumerate(fams):
        sub = clean[clean.dataset.map(family) == fam]
        for mi, m in enumerate(models):
            v = sub[sub.model == m]["ndcg@10"]
            if v.empty:
                continue
            mean, lo, hi = bootstrap_mean_ci(v.to_numpy(float), n_boot=n_boot)
            y = mi + (fi - (len(fams) - 1) / 2) * 0.25
            ax.errorbar([mean], [y], xerr=[[mean - lo], [hi - mean]], fmt="o", color=SERIES[fi], ms=6, lw=2,
                        mec="white", mew=1.2, label=fam if mi == 0 else None)
    ax.set_yticks(range(len(models)), models)
    ax.invert_yaxis()
    ax.set_xlabel("NDCG@10 on the test window (mean over users, 95% bootstrap CI)", color=INK2)
    ax.set_title("Ranking quality, clean data", loc="left", color=INK)
    style_axes(ax, "x")
    ax.legend(frameon=False, fontsize=9, loc="center")  # the middle of the axis is empty for both datasets
    savefig(fig, path)


def fig_robustness(rob: pd.DataFrame, path: Path) -> None:
    if rob.empty:
        return
    fams = list(dict.fromkeys(rob.family))
    fig, axes = plt.subplots(1, len(fams), figsize=(4.4 * len(fams) + 1.6, 0.36 * rob.model.nunique() + 1.8),
                             squeeze=False, sharey=True)
    corrs = list(dict.fromkeys(rob.corruption))
    models = [m for m in MODEL_ORDER if m in set(rob.model)]  # one shared row order for both panels
    for ax, fam in zip(axes[0], fams, strict=True):
        sub = rob[rob.family == fam]
        for ci, c in enumerate(corrs):
            s = sub[sub.corruption == c].set_index("model")
            ys = [mi + (ci - (len(corrs) - 1) / 2) * 0.22 for mi, m in enumerate(models) if m in s.index]
            xs = [100 * s.loc[m, "rel_drop"] for m in models if m in s.index]
            lo = [100 * (s.loc[m, "rel_drop"] - s.loc[m, "rel_lo"]) for m in models if m in s.index]
            hi = [100 * (s.loc[m, "rel_hi"] - s.loc[m, "rel_drop"]) for m in models if m in s.index]
            ax.errorbar(xs, ys, xerr=[lo, hi], fmt="o", color=SERIES[ci], ms=5, lw=1.6, mec="white", label=c)
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set_title(fam, loc="left", color=INK, fontsize=10)
        ax.set_xlabel("NDCG@10 drop vs clean, % of clean (paired by user)", color=INK2, fontsize=8)
        style_axes(ax, "x")
    axes[0][0].set_yticks(range(len(models)), models)
    axes[0][0].invert_yaxis()
    axes[0][-1].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("Robustness to noisy and fake training events", x=0.02, ha="left", color=INK)
    savefig(fig, path)


def fig_profiles(prof: pd.DataFrame, path: Path, n_boot: int) -> None:
    if prof.empty:
        return
    first = sorted(prof.dataset.unique())[0]
    prof = prof[prof.dataset == first]  # same users across corruptions
    corrs = list(dict.fromkeys(prof.corruption))
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for ci, c in enumerate(corrs):
        sub = prof[prof.corruption == c]
        for wi, w in enumerate(WEIGHTINGS):
            m, lo, hi = bootstrap_mean_ci(sub[f"cos_{w}"].to_numpy(float), n_boot=n_boot)
            x = wi + (ci - (len(corrs) - 1) / 2) * 0.18
            ax.errorbar([x], [m], yerr=[[m - lo], [hi - m]], fmt="o", color=SERIES[ci], ms=5, lw=1.6, mec="white",
                        label=c if wi == 0 else None)
    ax.set_xticks(range(len(WEIGHTINGS)), [w.replace("_", "+") for w in WEIGHTINGS])
    ax.set_ylabel("cosine(profile topic mix, true preference)", color=INK2, fontsize=8)
    ax.set_title(f"Profile recovery ({first}, ground truth known)", loc="left", color=INK)
    style_axes(ax, "y")
    ax.legend(frameon=False, fontsize=8)
    savefig(fig, path)


def robustness_table(df: pd.DataFrame, n_boot: int, targets_by: dict[tuple[str, str], list[int]]) -> pd.DataFrame:
    rows = []
    for ds_name, g in df.groupby("dataset"):
        clean = g[g.corruption == "clean"]
        if clean.empty:
            continue
        for corr in [c for c in g.corruption.unique() if c != "clean"]:
            cor = g[g.corruption == corr]
            for m in set(clean.model) & set(cor.model):
                a = clean[clean.model == m].set_index("user")["ndcg@10"]
                b = cor[cor.model == m].set_index("user")["ndcg@10"]
                common = a.index.intersection(b.index)
                if len(common) < 10:
                    continue
                av, bv = a.loc[common].to_numpy(float), b.loc[common].to_numpy(float)
                d, lo, hi = paired_bootstrap_diff_ci(av, bv, n_boot=n_boot)
                base = av.mean()
                rec = {"dataset": ds_name, "family": family(ds_name), "corruption": corr, "model": m, "n": len(common),
                       "clean": base, "corrupted": bv.mean(), "drop": d, "lo": lo, "hi": hi,
                       "rel_drop": d / base if base else np.nan, "rel_lo": lo / base if base else np.nan,
                       "rel_hi": hi / base if base else np.nan, "p": paired_permutation_p(av, bv)}
                tg = set(targets_by.get((ds_name, corr), []))
                if tg:
                    exp_c = cor[cor.model == m].top10.apply(lambda t, tg=tg: bool(tg.intersection(t)))
                    exp_0 = clean[clean.model == m].top10.apply(lambda t, tg=tg: bool(tg.intersection(t)))
                    rec["shill_exposure"] = float(exp_c.mean())
                    rec["shill_exposure_clean"] = float(exp_0.mean())
                rows.append(rec)
    t = pd.DataFrame(rows)
    if not t.empty:
        t["p_holm"] = holm(t.p.tolist())
    return t


def pairwise(df: pd.DataFrame, ref: str, n_boot: int) -> pd.DataFrame:
    rows = []
    clean = df[df.corruption == "clean"]
    for fam, g in clean.groupby(clean.dataset.map(family)):
        r = g[g.model == ref].set_index(["dataset", "user"])["ndcg@10"]
        for m in models_in(g):
            if m == ref:
                continue
            x = g[g.model == m].set_index(["dataset", "user"])["ndcg@10"]
            common = x.index.intersection(r.index)
            a, b = x.loc[common].to_numpy(float), r.loc[common].to_numpy(float)
            d, lo, hi = paired_bootstrap_diff_ci(a, b, n_boot=n_boot)
            rows.append({"family": fam, "model": m, "n": len(common), "diff": d, "lo": lo, "hi": hi,
                         "p": paired_permutation_p(a, b)})
    t = pd.DataFrame(rows)
    if not t.empty:
        t["p_holm"] = holm(t.p.tolist())
    return t


def fmt_p(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def build_report(run_dirs: list[Path], out: Path, n_boot: int = 2000) -> dict[str, Any]:
    df = pd.concat([pd.read_json(records_file(d, "users"), lines=True) for d in run_dirs], ignore_index=True)
    profs = [p for d in run_dirs if (p := records_file(d, "profiles")) is not None]
    prof = pd.concat([pd.read_json(p, lines=True) for p in profs], ignore_index=True) if profs else pd.DataFrame()
    metas = [json.loads(p.read_text()) for d in run_dirs for p in sorted((d / "meta").glob("*/run_meta.json"))]
    figs = out / "figures"
    fig_main(df, figs / "ndcg_clean.png", n_boot)
    targets_by0 = {(m["dataset"], m["corruption"]): m.get("shill_targets") or [] for m in metas}
    rob = robustness_table(df, n_boot, targets_by0)
    fig_robustness(rob, figs / "robustness.png")
    fig_profiles(prof, figs / "profile_recovery.png", n_boot)
    pw = pairwise(df, "pop", n_boot)

    L = ["# noisy_profiles results", "",
         "All numbers come from `results/runs/*/users.jsonl[.gz]` (one record per test user, model, dataset and "
         "corruption). 95 % percentile bootstrap CIs over users. Regenerate with `make report`.", "",
         "![ndcg](figures/ndcg_clean.png)", "", "## What was run", "",
         "| dataset | corruption | test users | val users | t_val (day) | t_test (day) | hybrid λ | SASRec fit s |",
         "|---|---|---|---|---|---|---|---|"]
    for m in metas:
        lam = m["models"].get("hybrid_sasrec+text", {}).get("lam")
        L.append(f"| {m['dataset']} | {m['corruption']} | {m['n_test_users']} | {m['n_val_users']} | "
                 f"{m['t_val']:.1f} | {m['t_test']:.1f} | {lam} | {m['models'].get('sasrec', {}).get('fit_s')} |")
    clean = df[df.corruption == "clean"]
    for fam, g in clean.groupby(clean.dataset.map(family)):
        n_ds = g.dataset.nunique()
        L += ["", f"## {fam}: ranking, cold start and calibration (clean data)", "",
              f"{n_ds} dataset seed(s) pooled; {g[g.model == 'pop'].shape[0]} test users. Cold users: fewer than "
              f"{COLD_USER_MAX} events before the test window. Cold-item recall: share of a user's test items that had no "
              "interactions before the window, found in the top-20 (users with at least one such item). Calibration: "
              "Steck KL between the category mix of history and top-10 (lower = closer).", "",
              "| model | NDCG@10 | Recall@20 | NDCG@10 cold users | cold-item Recall@20 | calibration KL@10 |",
              "|---|---|---|---|---|---|"]
        for m in models_in(g):
            s = g[g.model == m]
            cold = s[s.n_hist < COLD_USER_MAX]
            L.append(f"| {m} | {ci_str(s['ndcg@10'], n_boot)} | {ci_str(s['recall@20'], n_boot)} | "
                     f"{ci_str(cold['ndcg@10'], n_boot)} (n={len(cold)}) | "
                     f"{ci_str(s['cold_recall@20'], n_boot)} (n={int(s['cold_recall@20'].notna().sum())}) | "
                     f"{ci_str(s['calib_kl@10'], n_boot, digits=3)} |")
        if g.dataset.nunique() > 1:
            L += ["", "Per dataset seed (NDCG@10):", "", "| model | " + " | ".join(sorted(g.dataset.unique())) + " |",
                  "|---|" + "---|" * g.dataset.nunique()]
            for m in models_in(g):
                cells = [f"{g[(g.model == m) & (g.dataset == d)]['ndcg@10'].mean():.4f}" for d in sorted(g.dataset.unique())]
                L.append(f"| {m} | " + " | ".join(cells) + " |")
    if not pw.empty:
        L += ["", "## Each model vs popularity (same users, clean data)", "",
              "Paired difference in per-user NDCG@10; sign-flip permutation test; Holm over all rows.", "",
              "| dataset | model | users | diff [95% CI] | p (Holm) |", "|---|---|---|---|---|"]
        for _, r in pw.iterrows():
            L.append(f"| {r.family} | {r.model} | {r.n} | {r['diff']:+.4f} [{r.lo:+.4f}, {r.hi:+.4f}] | {fmt_p(r.p_holm)} |")
    if not prof.empty:
        L += ["", "## Profile recovery (synthetic only)", "", "![profiles](figures/profile_recovery.png)", "",
              "Cosine between each profile's topic mix and the user's true topic preference at the test cut-off; "
              "mean over test users with history.", "",
              "| dataset | corruption | users | " + " | ".join(WEIGHTINGS) + " | top-topic accuracy (uniform → robust) |",
              "|---|---|---|" + "---|" * len(WEIGHTINGS) + "---|"]
        for (dsn, c), g in prof.groupby(["dataset", "corruption"], sort=False):
            cells = [ci_str(g[f"cos_{w}"], n_boot, digits=3) for w in WEIGHTINGS]
            L.append(f"| {dsn} | {c} | {len(g)} | " + " | ".join(cells) +
                     f" | {g['top1_uniform'].mean():.3f} → {g['top1_robust'].mean():.3f} |")
        base_p = prof[prof.corruption == "clean"]
        if not base_p.empty:
            L += ["", "Paired difference vs `uniform` on clean data (same users, all synthetic seeds):", "",
                  "| weighting | cosine diff [95% CI] | p (Holm) |", "|---|---|---|"]
            rows = []
            for w in WEIGHTINGS[1:]:
                a, b = base_p[f"cos_{w}"].to_numpy(float), base_p["cos_uniform"].to_numpy(float)
                d, lo, hi = paired_bootstrap_diff_ci(a, b, n_boot=n_boot)
                rows.append((w, d, lo, hi, paired_permutation_p(a, b)))
            for (w, d, lo, hi, _), ph in zip(rows, holm([r[4] for r in rows]), strict=True):
                L.append(f"| {w} | {d:+.4f} [{lo:+.4f}, {hi:+.4f}] | {fmt_p(ph)} |")
    if not rob.empty:
        L += ["", "## Robustness to noisy and fake training events", "", "![robustness](figures/robustness.png)", "",
              "Models are retrained on corrupted data and scored on the same genuine test users. Drop = clean − corrupted "
              "NDCG@10, paired by user; sign-flip permutation test, Holm over all rows. Shilling exposure = share of genuine "
              "test users with at least one of the 5 attacked items in their top-10, for the model trained on clean data "
              "→ on attacked data.", "",
              "| dataset | corruption | model | users | clean | corrupted | drop [95% CI] | p (Holm) | attacked-item exposure |",
              "|---|---|---|---|---|---|---|---|---|"]
        for _, r in rob.sort_values(["dataset", "corruption", "model"]).iterrows():
            sh = (f"{100 * r.shill_exposure_clean:.1f} % → {100 * r.shill_exposure:.1f} %"
                  if "shill_exposure" in r and pd.notna(r.get("shill_exposure")) else "–")
            L.append(f"| {r.dataset} | {r.corruption} | {r.model} | {r.n} | {r.clean:.4f} | {r.corrupted:.4f} | "
                     f"{r['drop']:+.4f} [{r.lo:+.4f}, {r.hi:+.4f}] | {fmt_p(r.p_holm)} | {sh} |")
    (out / "report.md").write_text("\n".join(L) + "\n")
    summary = {"robustness": rob.to_dict(orient="records"), "vs_pop": pw.to_dict(orient="records"),
               "n_records": int(len(df))}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    return summary
