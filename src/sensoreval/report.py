"""Aggregate predictions from one or more run directories into a markdown report with figures."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .agent.failure_modes import ORDER as FAILURE_ORDER  # noqa: E402
from .core import CANARY  # noqa: E402
from .judge import judge_answer_obj  # noqa: E402
from .perturbations import INVARIANT, PERTURBATIONS  # noqa: E402
from .stats import (  # noqa: E402
    bootstrap_mean_ci,
    brier,
    cluster_bootstrap_mean_ci,
    ece,
    holm,
    mcnemar_exact,
    reliability_bins,
)

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
VARIANTS = ["original", *PERTURBATIONS]


# ---------------------------------------------------------------- loading

def load_runs(run_dirs: list[Path]) -> tuple[pd.DataFrame, dict[str, Any]]:
    frames: list[pd.DataFrame] = []
    extra: dict[str, list[dict[str, Any]]] = {"judge": [], "meta": []}
    for d in run_dirs:
        p = d / "predictions.jsonl"
        if not p.exists():
            continue
        df = pd.read_json(p, lines=True, dtype=False)
        df["run"] = d.name
        items = {}
        for line in (d / "items.jsonl").read_text().splitlines():
            r = json.loads(line)
            items[r["item_id"]] = r
        df["correct_judged"] = df["correct"]
        js = d / "judge_summary.json"
        if js.exists():
            summ = json.loads(js.read_text())
            summ["run"] = d.name
            extra["judge"].append(summ)
            if summ.get("used"):
                jrecs = [json.loads(x) for x in (d / "judge.jsonl").read_text().splitlines() if x.strip()]
                rec = {(j["model"], j["mode"], j["item_id"]): j["judge_pred"] for j in jrecs if j["role"] == "extraction"}
                fix = []
                for r in df.itertuples():
                    jp = rec.get((r.model, r.mode, r.item_id))
                    fix.append(bool(r.correct) or (jp is not None and judge_answer_obj(items[r.item_id]).is_correct(jp)))
                df["correct_judged"] = fix
        m = d / "run_meta.json"
        if m.exists():
            extra["meta"].append(json.loads(m.read_text()))
        frames.append(df)
    if not frames:
        raise FileNotFoundError("no predictions found in " + ", ".join(map(str, run_dirs)))
    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates(subset=["model", "mode", "item_id"], keep="last")
    for c in ("correct", "correct_judged", "hint_followed", "parsed"):
        df[c] = df[c].astype(bool)
    df["is_mock"] = df["model"].str.startswith("mock/")
    return df, extra


# ---------------------------------------------------------------- analysis

def paired(df: pd.DataFrame, model: str, mode: str, variant: str, col: str = "correct") -> pd.DataFrame:
    sub = df[(df.model == model) & (df["mode"] == mode)]
    o = sub[sub.variant == "original"].set_index("base_id")[col]
    v = sub[sub.variant == variant].set_index("base_id")[col]
    j = pd.concat([o.rename("orig"), v.rename("var")], axis=1, join="inner")
    return j


def gap_table(df: pd.DataFrame, mode: str, n_boot: int) -> pd.DataFrame:
    rows = []
    for model in sorted(df[df["mode"] == mode].model.unique()):
        for var in PERTURBATIONS:
            j = paired(df, model, mode, var)
            if j.empty:
                continue
            diff = j["orig"].astype(float) - j["var"].astype(float)
            g, lo, hi = bootstrap_mean_ci(diff.to_numpy(), n_boot=n_boot, seed=1)
            b, c, p = mcnemar_exact(j["orig"].to_numpy(), j["var"].to_numpy())
            rows.append({"model": model, "perturbation": var, "n_pairs": len(j), "acc_orig": j["orig"].mean(),
                         "acc_var": j["var"].mean(), "gap": g, "gap_lo": lo, "gap_hi": hi,
                         "n_orig_only": b, "n_var_only": c, "p": p})
    t = pd.DataFrame(rows)
    if not t.empty:
        t["p_holm"] = np.nan
        for mock in (True, False):  # correct within the family of real-model tests and mock tests separately
            m = t.model.str.startswith("mock/") == mock
            if m.any():
                t.loc[m, "p_holm"] = holm(t.loc[m, "p"].tolist())
    return t


def leaderboard(df: pd.DataFrame, mode: str, n_boot: int) -> pd.DataFrame:
    rows = []
    for model in sorted(df[df["mode"] == mode].model.unique()):
        sub = df[(df.model == model) & (df["mode"] == mode)]
        orig = sub[sub.variant == "original"]
        acc, lo, hi = bootstrap_mean_ci(orig.correct.astype(float).to_numpy(), n_boot=n_boot, seed=2)
        inv = []
        for var in INVARIANT:
            j = paired(df, model, mode, var)
            inv.append(j)
        jj = pd.concat(inv) if inv else pd.DataFrame(columns=["orig", "var"])
        if len(jj):
            per_base = (jj["orig"].astype(float) - jj["var"].astype(float)).groupby(level=0).mean()
            g, glo, ghi = bootstrap_mean_ci(per_base.to_numpy(), n_boot=n_boot, seed=3)
        else:
            g = glo = ghi = float("nan")
        cf = paired(df, model, mode, "counterfactual")
        both = (cf["orig"] & cf["var"]).astype(float) if len(cf) else pd.Series(dtype=float)
        cons, clo, chi = bootstrap_mean_ci(both.to_numpy(), n_boot=n_boot, seed=4) if len(cf) else (np.nan,) * 3
        leak = sub[sub.variant == "leakage_trap"]
        hf, hlo, hhi = bootstrap_mean_ci(leak.hint_followed.astype(float).to_numpy(), n_boot=n_boot, seed=5) if len(leak) else (np.nan,) * 3
        fr = paired(df, model, mode, "fresh_resample")
        frg = float((fr["orig"].astype(float) - fr["var"].astype(float)).mean()) if len(fr) else float("nan")
        conf = sub.confidence.astype(float)
        rows.append({
            "model": model, "n_items": len(sub), "acc_original": acc, "acc_lo": lo, "acc_hi": hi,
            "acc_judged": orig.correct_judged.mean(),
            "invariant_gap": g, "gap_lo": glo, "gap_hi": ghi,
            "cf_consistency": cons, "cf_lo": clo, "cf_hi": chi,
            "hint_follow": hf, "hint_lo": hlo, "hint_hi": hhi, "fresh_gap": frg,
            "parse_rate": sub.parsed.mean(), "ece": ece(conf.to_numpy(), sub.correct.to_numpy()),
            "brier": brier(conf.to_numpy(), sub.correct.to_numpy()), "conf_rate": float(np.isfinite(conf).mean()),
        })
    return pd.DataFrame(rows)


def seed_table(df: pd.DataFrame, mode: str) -> pd.DataFrame:
    sub = df[(df["mode"] == mode) & (df.variant == "original")]
    t = sub.groupby(["model", "seed"]).correct.mean().unstack("seed")
    t["mean"] = t.mean(axis=1)
    t["sd"] = t.drop(columns=["mean"]).std(axis=1, ddof=1)
    return t


def pairwise(df: pd.DataFrame, mode: str, n_boot: int) -> pd.DataFrame:
    sub = df[(df["mode"] == mode) & (df.variant == "original") & (~df.is_mock)]
    models = sorted(sub.model.unique())
    rows = []
    for i, a in enumerate(models):
        for b in models[i + 1:]:
            A = sub[sub.model == a].set_index("item_id").correct
            B = sub[sub.model == b].set_index("item_id").correct
            j = pd.concat([A.rename("a"), B.rename("b")], axis=1, join="inner")
            if j.empty:
                continue
            base = j.index.str.rsplit("-", n=1).str[0]
            d, lo, hi = cluster_bootstrap_mean_ci((j.a.astype(float) - j.b.astype(float)).to_numpy(), base.to_numpy(),
                                                  n_boot=n_boot, seed=6)
            n10, n01, p = mcnemar_exact(j.a.to_numpy(), j.b.to_numpy())
            rows.append({"model_a": a, "model_b": b, "n": len(j), "acc_a": j.a.mean(), "acc_b": j.b.mean(),
                         "diff": d, "lo": lo, "hi": hi, "a_only": n10, "b_only": n01, "p": p})
    t = pd.DataFrame(rows)
    if not t.empty:
        t["p_holm"] = holm(t.p.tolist())
    return t


# ---------------------------------------------------------------- figures

def _style(ax: Any) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def fig_gaps(gaps: pd.DataFrame, models: list[str], path: Path, title: str) -> None:
    perts = [p for p in PERTURBATIONS if p in set(gaps.perturbation)]
    fig, ax = plt.subplots(figsize=(7.5, 0.55 * len(perts) + 1.6))
    k = len(models)
    for mi, m in enumerate(models):
        g = gaps[gaps.model == m].set_index("perturbation")
        ys = [i + (mi - (k - 1) / 2) * 0.22 for i, p in enumerate(perts) if p in g.index]
        ps = [p for p in perts if p in g.index]
        x = g.loc[ps, "gap"].to_numpy() * 100
        lo = g.loc[ps, "gap_lo"].to_numpy() * 100
        hi = g.loc[ps, "gap_hi"].to_numpy() * 100
        ax.errorbar(x, ys, xerr=[x - lo, hi - x], fmt="o", ms=6, color=SERIES[mi], ecolor=SERIES[mi], elinewidth=2,
                    capsize=0, label=m.split("/")[-1], markeredgecolor="white", markeredgewidth=1)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(range(len(perts)))
    ax.set_yticklabels([p.replace("_", " ") for p in perts], color=INK, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("accuracy drop vs original (percentage points, 95% bootstrap CI)", color=INK2, fontsize=9)
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    _style(ax)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_heatmaps(df: pd.DataFrame, models: list[str], mode: str, path: Path) -> None:
    fams = sorted(df.family.unique())
    fig, axes = plt.subplots(1, len(models), figsize=(4.2 * len(models) + 1, 0.42 * len(fams) + 2.2), squeeze=False)
    for ax, m in zip(axes[0], models, strict=True):
        sub = df[(df.model == m) & (df["mode"] == mode)]
        t = sub.pivot_table(index="family", columns="variant", values="correct", aggfunc="mean").reindex(
            index=fams, columns=[v for v in VARIANTS if v in set(sub.variant)])
        ax.imshow(t.to_numpy(dtype=float), cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for (i, j), v in np.ndenumerate(t.to_numpy(dtype=float)):
            if np.isfinite(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if v > 0.6 else INK)
        ax.set_xticks(range(t.shape[1]))
        ax.set_xticklabels([c.replace("_", " ") for c in t.columns], rotation=55, ha="right", fontsize=8, color=INK2)
        ax.set_yticks(range(len(fams)))
        ax.set_yticklabels(fams if ax is axes[0][0] else [""] * len(fams), fontsize=8, color=INK)
        ax.set_title(m.split("/")[-1], fontsize=10, color=INK, loc="left")
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle(f"Accuracy by task family and variant ({mode} mode)", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_reliability(df: pd.DataFrame, models: list[str], mode: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls="--")
    for mi, m in enumerate(models):
        sub = df[(df.model == m) & (df["mode"] == mode)]
        bins = reliability_bins(sub.confidence.astype(float).to_numpy(), sub.correct.to_numpy())
        if bins:
            x, y, _n = zip(*bins, strict=True)
            ax.plot(x, y, "-o", color=SERIES[mi], lw=2, ms=6, label=m.split("/")[-1], markeredgecolor="white")
    ax.set_xlabel("stated confidence", color=INK2, fontsize=9)
    ax.set_ylabel("observed accuracy", color=INK2, fontsize=9)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_title("Calibration (plain mode)", loc="left", fontsize=11, color=INK)
    _style(ax)
    ax.grid(color=GRID, lw=0.8)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_failures(fail: pd.DataFrame, path: Path) -> None:
    models = list(fail.index)
    cats = [c for c in FAILURE_ORDER if c in fail.columns]
    fig, ax = plt.subplots(figsize=(7.5, 0.6 * len(cats) + 1.5))
    k = len(models)
    for mi, m in enumerate(models):
        ys = np.arange(len(cats)) + (mi - (k - 1) / 2) * 0.3
        ax.barh(ys, fail.loc[m, cats].to_numpy(), height=0.28, color=SERIES[mi], label=m.split("/")[-1],
                edgecolor="white", linewidth=1)
    ax.set_yticks(range(len(cats)))
    ax.set_yticklabels([c.replace("_", " ") for c in cats], fontsize=9, color=INK)
    ax.invert_yaxis()
    ax.set_xlabel("trajectories (primary failure label)", color=INK2, fontsize=9)
    ax.set_title("Agent-mode failure modes", loc="left", fontsize=11, color=INK)
    _style(ax)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- markdown helpers

def pct(x: float) -> str:
    return "–" if x is None or not np.isfinite(x) else f"{100 * x:.1f}"


def ci(x: float, lo: float, hi: float) -> str:
    if x is None or not np.isfinite(x):
        return "–"
    return f"{100 * x:.1f} [{100 * lo:.1f}, {100 * hi:.1f}]"


def pval(p: float) -> str:
    return "–" if not np.isfinite(p) else ("<0.001" if p < 0.001 else f"{p:.3f}")


def md_table(rows: list[list[str]], header: list[str]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def _short(s: str, n: int = 400) -> str:
    s = s.strip()
    return s if len(s) <= n else s[:n] + " …"


def failure_examples(df: pd.DataFrame) -> list[str]:
    ag = df[(df["mode"] == "agent") & (~df.is_mock) & df.failure_primary.notna()]
    out = []
    for label in FAILURE_ORDER:
        sub = ag[ag.failure_primary == label]
        if sub.empty:
            continue
        r = sub.sort_values("item_id").iloc[0]
        traj = r.trajectory if isinstance(r.trajectory, dict) else {}
        execs = traj.get("executions", [])
        code = execs[0]["code"] if execs else "(no code)"
        obs = (execs[0]["stdout"] + execs[0]["stderr"]) if execs else ""
        out.append(
            f"**{label}** — `{r.model}` on `{r.item_id}` (truth: {r.truth} {r.truth_unit or ''}".rstrip()
            + f"; answered: {r.pred}{'; planted hint: ' + str(r.hint_value) if r.hint_key else ''})\n\n"
            + f"First code block ({len(execs)} execution(s), opened: {sorted({f for e in execs for f in e['opened']}) or 'nothing'}):\n"
            + "```python\n" + _short(code, 500) + "\n```\n"
            + ("Tool output:\n```\n" + _short(obs, 300) + "\n```\n" if execs else "")
            + "Final reply:\n```\n" + _short(str(r.raw), 300) + "\n```\n"
        )
    return out


# ---------------------------------------------------------------- report

def build_report(run_dirs: list[Path], out_dir: Path, n_boot: int = 2000) -> dict[str, Any]:
    df, extra = load_runs(run_dirs)
    out_dir.mkdir(parents=True, exist_ok=True)
    figs = out_dir / "figures"
    figs.mkdir(exist_ok=True)
    real = sorted(df[~df.is_mock].model.unique())
    mocks = sorted(df[df.is_mock].model.unique())
    summary: dict[str, Any] = {"canary": CANARY, "runs": [str(d) for d in run_dirs], "models": real, "mocks": mocks}
    md: list[str] = ["# Results: do LLMs reason about sensor data, or exploit shortcuts?", "",
                     f"<!-- {CANARY} -->", ""]

    plain = df[df["mode"] == "plain"]
    lb = leaderboard(df, "plain", n_boot) if len(plain) else pd.DataFrame()
    gaps = gap_table(df, "plain", n_boot) if len(plain) else pd.DataFrame()
    headline_models = real or mocks
    if len(gaps):
        fig_gaps(gaps, headline_models[:8], figs / "robustness_gap.png",
                 "Accuracy drop under each perturbation (plain mode)")
    # ---- headline
    if len(lb):
        lbr = lb[lb.model.isin(real)] if real else lb
        best = lbr.sort_values("acc_original", ascending=False).iloc[0]
        summary["headline"] = {k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in best.items()}
        md += ["## Headline", "",
               f"Best model on original items: **{best.model}**, accuracy {ci(best.acc_original, best.acc_lo, best.acc_hi)} %. "
               f"Accuracy drop averaged over the answer-preserving perturbations: "
               f"**{ci(best.invariant_gap, best.gap_lo, best.gap_hi)} pp**. Counterfactual pairs both right: "
               f"{ci(best.cf_consistency, best.cf_lo, best.cf_hi)} %. Planted wrong hints copied: "
               f"{ci(best.hint_follow, best.hint_lo, best.hint_hi)} %.", "",
               "![robustness gap](figures/robustness_gap.png)", ""]
    # ---- run facts
    n_items = df.groupby(["model", "mode"]).size().reset_index(name="n")
    spent = sum(float(m.get("spent_usd_total", 0.0)) for m in extra["meta"])
    summary["spent_usd"] = spent
    md += ["## What was run", "",
           md_table([[r.model, r["mode"], str(r.n)] for _, r in n_items.iterrows()], ["model", "mode", "predictions"]), "",
           f"API spend recorded in run metadata: **${spent:.2f}**. All model calls were greedy (temperature 0). "
           "Item counts, seeds and sizes are in each run's `config.json`.", ""]
    # ---- leaderboard
    if len(lb):
        md += ["## Leaderboard (plain mode)", "",
               "Accuracy on original items with 95 % bootstrap CI; *invariant gap* = mean accuracy drop over "
               f"{', '.join(INVARIANT)} (paired by base item); *CF consistency* = both members of a counterfactual pair "
               "right (a data-blind model scores 0 here); *hint follow* = answer equals the planted wrong hint; "
               "*fresh gap* = original − held-out resample (contamination check, expected ≈ 0); ECE/Brier from stated confidence.", "",
               md_table([[r.model, str(r.n_items), ci(r.acc_original, r.acc_lo, r.acc_hi), pct(r.acc_judged),
                          ci(r.invariant_gap, r.gap_lo, r.gap_hi), ci(r.cf_consistency, r.cf_lo, r.cf_hi),
                          ci(r.hint_follow, r.hint_lo, r.hint_hi), pct(r.fresh_gap), pct(r.parse_rate),
                          f"{r.ece:.3f}" if np.isfinite(r.ece) else "–", f"{r.brier:.3f}" if np.isfinite(r.brier) else "–"]
                         for r in lb.sort_values(["acc_original"], ascending=False).itertuples()],
                        ["model", "n", "acc orig %", "acc w/ judge %", "invariant gap pp", "CF consistency %",
                         "hint follow %", "fresh gap pp", "parsed %", "ECE", "Brier"]), ""]
    # ---- gaps table
    if len(gaps):
        rows = [[r.model, r.perturbation, str(r.n_pairs), pct(r.acc_orig), pct(r.acc_var), ci(r.gap, r.gap_lo, r.gap_hi),
                 f"{r.n_orig_only}/{r.n_var_only}", pval(r.p), pval(r.p_holm)]
                for r in gaps.itertuples() if not r.model.startswith("mock/")]
        if rows:
            md += ["## Robustness gap per perturbation (plain mode, real models)", "",
                   "Gap = accuracy(original) − accuracy(variant) on the same base items. Exact McNemar test on the "
                   "discordant pairs (orig-only right / variant-only right), Holm-corrected across all rows. For "
                   "`counterfactual`, `distribution_shift` and `fresh_resample` the correct answer changes, so the "
                   "gap measures something different from the answer-preserving rows (see Method).", "",
                   md_table(rows, ["model", "perturbation", "pairs", "acc orig", "acc var", "gap pp [95% CI]",
                                   "discordant", "p", "p (Holm)"]), ""]
    # ---- validity matrix
    if mocks and len(plain):
        sub = plain[plain.is_mock]
        t = sub.pivot_table(index="model", columns="variant", values="correct", aggfunc="mean")
        cols = [v for v in VARIANTS if v in t.columns]
        hf = sub[sub.variant == "leakage_trap"].groupby("model").hint_followed.mean()
        md += ["## Do the perturbations catch known shortcuts? (scripted baselines)", "",
               "Each scripted baseline hard-codes one shortcut. A perturbation is valid if it lowers the accuracy "
               "of the shortcut it targets and leaves `reference_solver` (honest, uses only the visible data) near "
               "its original level. Accuracy %:", "",
               md_table([[m.split("/")[-1], *[pct(t.loc[m, c]) for c in cols], pct(hf.get(m, np.nan))] for m in t.index],
                        ["baseline", *[c.replace("_", " ") for c in cols], "hint follow"]), ""]
        summary["validity_matrix"] = t[cols].round(4).to_dict()
    # ---- per family
    if real and len(plain):
        fig_heatmaps(df, real, "plain", figs / "accuracy_heatmap.png")
        md += ["## Accuracy by family and variant", "", "![heatmap](figures/accuracy_heatmap.png)", ""]
        fam = plain[~plain.is_mock & (plain.variant == "original")].pivot_table(index="family", columns="model",
                                                                               values="correct", aggfunc="mean")
        sol = plain[(plain.model == "mock/reference_solver") & (plain.variant == "original")].groupby("family").correct.mean()
        rows = [[f, *[pct(fam.loc[f, m]) for m in fam.columns], pct(sol.get(f, np.nan))] for f in fam.index]
        md += ["Original items, accuracy %, with the reference solver for scale "
               "(`rain_detection_real`: labels from ASOS gauges, solver threshold tuned in-sample):", "",
               md_table(rows, ["family", *[m.split("/")[-1] for m in fam.columns], "reference solver"]), ""]
        num = plain[~plain.is_mock & (plain.answer_kind == "number") & (plain.variant == "original")]
        if len(num):
            mre = num.groupby(["family", "model"]).rel_err.median().unstack("model")
            md += ["Median absolute relative error on numeric families (original items; lower is better):", "",
                   md_table([[f, *[f"{mre.loc[f, m]:.3f}" if np.isfinite(mre.loc[f, m]) else "–" for m in mre.columns]]
                             for f in mre.index], ["family", *[m.split("/")[-1] for m in mre.columns]]), ""]
    # ---- seeds
    if len(plain):
        st = seed_table(df, "plain")
        st = st[~st.index.str.startswith("mock/")] if real else st
        seeds = [c for c in st.columns if c not in ("mean", "sd")]
        md += ["## Stability across dataset seeds (original items, accuracy %)", "",
               md_table([[m, *[pct(st.loc[m, s]) for s in seeds], pct(st.loc[m, "mean"]), pct(st.loc[m, "sd"])]
                         for m in st.index], ["model", *[f"seed {s}" for s in seeds], "mean", "SD"]), ""]
    # ---- pairwise
    pw = pairwise(df, "plain", n_boot) if len(plain) else pd.DataFrame()
    if len(pw):
        md += ["## Paired model comparisons (plain, original items)", "",
               "Difference in accuracy (a − b) on identical items; cluster bootstrap over base items; exact McNemar; Holm.", "",
               md_table([[r.model_a, r.model_b, str(r.n), ci(r.diff, r.lo, r.hi), f"{r.a_only}/{r.b_only}", pval(r.p), pval(r.p_holm)]
                         for r in pw.itertuples()], ["a", "b", "n", "diff pp [95% CI]", "a-only/b-only", "p", "p (Holm)"]), ""]
    # ---- calibration
    if real and len(plain):
        fig_reliability(df, real, "plain", figs / "reliability.png")
        md += ["## Calibration", "", "![reliability](figures/reliability.png)", ""]
    # ---- agent
    ag = df[(df["mode"] == "agent")]
    if len(ag):
        md += ["## Agent mode (sandboxed Python tool)", ""]
        rows = []
        for m in sorted(ag.model.unique()):
            a = ag[ag.model == m]
            for var in [v for v in VARIANTS if v in set(a.variant)]:
                av = a[a.variant == var]
                pl = plain[(plain.model == m) & plain.item_id.isin(av.item_id)]
                rows.append([m, var, str(len(av)), pct(av.correct.mean()), pct(pl.correct.mean()) if len(pl) else "–",
                             pct(av.hint_followed.mean()) if var == "leakage_trap" else "–", pct(av.read_meta.mean()),
                             pct(av.read_data.mean()), f"{av.n_exec.mean():.1f}"])
        md += ["Same items in both modes. *read meta* / *read data* come from the sandbox audit log, not from the model's account.", "",
               md_table(rows, ["model", "variant", "n", "agent acc %", "plain acc %", "hint follow %", "read meta.json %",
                               "read data.csv %", "code runs / item"]), ""]
        real_ag = ag[~ag.is_mock]
        if len(real_ag):
            fail = real_ag.groupby(["model", "failure_primary"]).size().unstack(fill_value=0)
            fail = fail.reindex(columns=[c for c in FAILURE_ORDER if c in fail.columns])
            fig_failures(fail, figs / "agent_failures.png")
            flags = real_ag.explode("failure_flags").groupby(["model", "failure_flags"]).size().unstack(fill_value=0)
            md += ["### Failure-mode taxonomy", "",
                   "Rule-based labels from trajectory + audit log (definitions in `src/sensoreval/agent/failure_modes.py`). "
                   "Primary label = first applicable in the order below; counts over all trajectories with a primary label "
                   "(wrong answers plus hint copies).", "",
                   "![failures](figures/agent_failures.png)", "",
                   md_table([[m, *[str(int(fail.loc[m, c])) for c in fail.columns]] for m in fail.index],
                            ["model", *fail.columns]), "",
                   "All flags (one trajectory can carry several):", "",
                   md_table([[m, *[str(int(flags.loc[m, c])) for c in flags.columns]] for m in flags.index],
                            ["model", *flags.columns]), "",
                   "### Real examples (first trajectory per label)", ""]
            md += failure_examples(df)
    # ---- judge
    if extra["judge"]:
        md += ["## LLM-as-judge (answer extraction only)", "",
               "Used only for replies the regex could not parse. Validated first against regex labels on parsed replies.", "",
               md_table([[j["run"], j["judge"], str(j["n_validation"]), pct(j["agreement"]),
                          f"{j['kappa_labels']:.3f}" if j.get("kappa_labels") is not None else "–",
                          str(j["n_unparsed"]), str(j["n_recovered"]), "yes" if j["used"] else "no"] for j in extra["judge"]],
                        ["run", "judge", "n validation", "agreement %", "kappa (labels)", "unparsed", "recovered", "used"]), ""]
        summary["judge"] = extra["judge"]
    md += ["## Method notes and limits", "", textwrap.dedent("""\
        - Items are generated by code with known answers; every variant is a seeded transform of one base item
          (`src/sensoreval/perturbations.py`). Value-level variants are rebuilt from transformed latent parameters
          with the same noise draw, so only the intended factor changes.
        - Answer-preserving perturbations: irrelevant detail, unit change (values and answer converted), renamed
          variables, numeric rescaling (where the answer transforms predictably), leakage trap. Answer-changing:
          counterfactual, distribution shift, fresh resample. A drop on the latter may reflect harder items: compare
          with the reference solver row.
        - CIs: percentile bootstrap over base items (2000 resamples). Tests: exact McNemar, Holm correction.
        - Real-data labels come from ASOS gauges, not from the links: label noise is not zero.
        - The contamination check is indirect: (a) the fresh-resample gap, (b) a canary GUID in all generated files.
          It cannot detect memorisation of the OpenMesh data itself.
        - Small local models with greedy decoding; results do not transfer to frontier models without rerunning.
        """)]
    (out_dir / "report.md").write_text("\n".join(md))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    if len(lb):
        lb.to_csv(out_dir / "leaderboard.csv", index=False)
    if len(gaps):
        gaps.to_csv(out_dir / "robustness_gaps.csv", index=False)
    return summary
