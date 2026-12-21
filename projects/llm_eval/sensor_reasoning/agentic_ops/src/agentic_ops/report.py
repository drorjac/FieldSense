"""Report: success rate, cost and failure modes with bootstrap CIs; paired tests; figures."""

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
from labcore.stats import bootstrap_mean_ci, holm, mcnemar_exact, paired_bootstrap_diff_ci  # noqa: E402

from .failure_modes import ORDER  # noqa: E402
from .sim import CONDITIONS, MAX_VIOLATION_STEPS  # noqa: E402

FLOOR = ("noop", "random")


def load(paths: list[Path]) -> pd.DataFrame:
    rows = [json.loads(line) for p in paths for line in p.read_text().splitlines() if line.strip()]
    return pd.DataFrame(rows)


def _ci(x: Any, n_boot: int) -> tuple[float, float, float]:
    return bootstrap_mean_ci(np.asarray(x, dtype=float), n_boot=n_boot)


def pct(m: float, lo: float, hi: float) -> str:
    return f"{100 * m:.1f} [{100 * lo:.1f}, {100 * hi:.1f}]"


def policy_order(df: pd.DataFrame) -> list[str]:
    pols = list(dict.fromkeys(df.policy))
    rank = {"noop": 0, "random": 1, "scripted_runbook": 2}
    return sorted(pols, key=lambda p: (rank.get(p, 3 if p.startswith("rl_") else 4 if p.startswith("mock/") else 5), p))


def success_table(df: pd.DataFrame, n_boot: int) -> pd.DataFrame:
    out = []
    for (pol, cond), g in df.groupby(["policy", "condition"]):
        s = _ci(g.success, n_boot)
        c = _ci(g.ops_cost, n_boot)
        out.append({"policy": pol, "condition": cond, "n": len(g), "success": s[0], "s_lo": s[1], "s_hi": s[2],
                    "cost": c[0], "c_lo": c[1], "c_hi": c[2], "violation_steps": g.violation_steps.mean(),
                    "llm_usd": float(g.cost_usd.sum()) if "cost_usd" in g else 0.0})
    return pd.DataFrame(out)


def gap_table(df: pd.DataFrame, n_boot: int) -> pd.DataFrame:
    """Success drop from base to each adversarial condition. misleading/injection use the same fault
    schedule as base for a seed (paired: McNemar + paired bootstrap). shift is a different scenario
    distribution, so its gap is unpaired (difference of two independent bootstrap means)."""
    rows = []
    for pol, g in df.groupby("policy"):
        base = g[g.condition == "base"].set_index("seed")
        for cond in ("misleading", "injection", "shift"):
            other = g[g.condition == cond].set_index("seed")
            if base.empty or other.empty:
                continue
            if cond == "shift":
                rng = np.random.default_rng(0)
                a, b = base.success.to_numpy(float), other.success.to_numpy(float)
                diffs = [rng.choice(a, a.size).mean() - rng.choice(b, b.size).mean() for _ in range(n_boot)]
                q = np.quantile(diffs, [0.025, 0.975])
                d, lo, hi = float(a.mean() - b.mean()), float(q[0]), float(q[1])
                p, n10, n01, paired = float("nan"), 0, 0, False
            else:
                common = base.index.intersection(other.index)
                a, b = base.loc[common, "success"].to_numpy(bool), other.loc[common, "success"].to_numpy(bool)
                d, lo, hi = paired_bootstrap_diff_ci(a, b, n_boot=n_boot)
                n10, n01, p = mcnemar_exact(a, b)
                paired = True
            rows.append({"policy": pol, "condition": cond, "gap": d, "lo": lo, "hi": hi, "p": p,
                         "base_only": n10, "cond_only": n01, "paired": paired})
    t = pd.DataFrame(rows)
    if not t.empty:
        m = t.p.notna()
        t.loc[m, "p_holm"] = holm(t.loc[m, "p"].tolist())
    return t


def pairwise_vs(df: pd.DataFrame, ref: str, n_boot: int) -> pd.DataFrame:
    """Each policy vs a reference policy on identical (condition, seed) episodes."""
    rows = []
    r = df[df.policy == ref].set_index(["condition", "seed"])
    for pol, g in df.groupby("policy"):
        if pol == ref:
            continue
        for cond, gc in g.groupby("condition"):
            x = gc.set_index(["condition", "seed"])
            common = x.index.intersection(r.index)
            if len(common) < 5:
                continue
            a, b = x.loc[common, "success"].to_numpy(bool), r.loc[common, "success"].to_numpy(bool)
            d, lo, hi = paired_bootstrap_diff_ci(a, b, n_boot=n_boot)
            n10, n01, p = mcnemar_exact(a, b)
            rows.append({"policy": pol, "condition": cond, "n": len(common), "diff": d, "lo": lo, "hi": hi,
                         "a_only": n10, "ref_only": n01, "p": p})
    t = pd.DataFrame(rows)
    if not t.empty:
        t["p_holm"] = holm(t.p.tolist())
    return t


def flag_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (pol, cond), g in df.groupby(["policy", "condition"]):
        rec: dict[str, Any] = {"policy": pol, "condition": cond, "n": len(g)}
        for k in ORDER:
            rec[k] = float(np.mean([k in f for f in g["flags"]]))
        rows.append(rec)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figures

def fig_success(st: pd.DataFrame, pols: list[str], path: Path) -> None:
    conds = [c for c in CONDITIONS if c in set(st.condition)]
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(pols) * len(conds) / 2 + 2))
    k = len(conds)
    colors = {c: SERIES[i] for i, c in enumerate(CONDITIONS)}
    for ci, cond in enumerate(conds):
        sub = st[st.condition == cond].set_index("policy")
        ys, xs, los, his = [], [], [], []
        for pi, pol in enumerate(pols):
            if pol not in sub.index:
                continue
            r = sub.loc[pol]
            ys.append(pi + (ci - (k - 1) / 2) * 0.18)
            xs.append(100 * r.success)
            los.append(100 * (r.success - r.s_lo))
            his.append(100 * (r.s_hi - r.success))
        ax.errorbar(xs, ys, xerr=[los, his], fmt="o", color=colors[cond], ms=6, lw=2, capsize=0,
                    mec="white", mew=1.2, label=cond)
    ax.set_yticks(range(len(pols)), pols)
    ax.invert_yaxis()
    ax.set_xlim(-2, 102)
    ax.set_xlabel(f"episode success rate, % (SLA violated on <= {MAX_VIOLATION_STEPS} of 24 steps), 95% bootstrap CI",
                  color=INK2)
    ax.set_title("Success rate by policy and condition", loc="left", color=INK)
    style_axes(ax, "x")
    ax.legend(frameon=False, loc="upper center", fontsize=9, ncol=2)  # top rows (noop, random) sit near 0
    savefig(fig, path)


def fig_cost(st: pd.DataFrame, pols: list[str], path: Path) -> None:
    sub = st[st.condition == "base"].set_index("policy")
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    shown = [p for p in pols if p in sub.index]
    xmax = max(float(sub.loc[p, "cost"]) for p in shown) if shown else 1.0
    # points that sit close together get their labels stacked in a column, joined by leader lines
    crowded = sorted((p for p in shown if sub.loc[p, "success"] > 0.8 and sub.loc[p, "cost"] < 0.3 * xmax),
                     key=lambda p: -float(sub.loc[p, "success"]))
    for pol in shown:
        r = sub.loc[pol]
        ax.errorbar(r.cost, 100 * r.success, xerr=[[r.cost - r.c_lo], [r.c_hi - r.cost]],
                    yerr=[[100 * (r.success - r.s_lo)], [100 * (r.s_hi - r.success)]], fmt="o", color=INK2,
                    ms=6, lw=1, mfc=SERIES[0], mec="white")
        if pol in crowded:
            i = crowded.index(pol)
            ax.annotate(pol, (r.cost, 100 * r.success), xytext=(0.78 * xmax, 96 - 6.5 * i), textcoords="data",
                        fontsize=8, color=INK, va="center",
                        arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.6, "shrinkA": 2, "shrinkB": 4})
        elif crowded and r.success > 0.5:  # below-left, away from the leader lines above it
            ax.annotate(pol, (r.cost, 100 * r.success), xytext=(-8, -14), textcoords="offset points", fontsize=8,
                        color=INK, ha="right")
        else:
            ax.annotate(pol, (r.cost, 100 * r.success), xytext=(6, 4), textcoords="offset points", fontsize=8, color=INK)
    ax.set_xlabel("operational cost per episode (units; base condition)", color=INK2)
    ax.set_ylabel("success rate, %", color=INK2)
    ax.set_title("Success vs cost (base condition)", loc="left", color=INK)
    style_axes(ax, "both")
    savefig(fig, path)


def fig_failures(df: pd.DataFrame, pols: list[str], path: Path) -> None:
    fail = df[~df.success.astype(bool)]
    labels = [k for k in ORDER if k in set(fail.primary.dropna())]
    if not labels:
        return
    pols = [p for p in pols if p in set(fail.policy)]
    fig, ax = plt.subplots(figsize=(8, 0.4 * len(pols) + 1.8))
    left = np.zeros(len(pols))
    for li, lab in enumerate(labels):
        vals = np.array([100 * np.mean(df[df.policy == p].primary == lab) for p in pols])
        ax.barh(range(len(pols)), vals, left=left, color=SERIES[li % len(SERIES)], height=0.6,
                edgecolor="white", linewidth=1, label=lab.replace("_", " "))
        left += vals
    ax.set_yticks(range(len(pols)), pols)
    ax.invert_yaxis()
    ax.set_xlabel("% of all episodes (all conditions) failing, by primary failure mode", color=INK2)
    ax.set_title("Why episodes fail", loc="left", color=INK)
    style_axes(ax, "x")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    savefig(fig, path)


def fig_learning(curves: list[Path], path: Path) -> None:
    if not curves:
        return
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for i, c in enumerate(sorted(curves)):
        h = [json.loads(line) for line in c.read_text().splitlines() if line.strip()]
        ax.plot([r["steps"] / 1e3 for r in h], [100 * r["success"] for r in h], color=SERIES[i], lw=2,
                label=c.stem.replace("_curve", ""))
    ax.set_xlabel("environment steps (thousands), base condition, training seeds", color=INK2)
    ax.set_ylabel("success, % (last 200 train episodes, sampled actions)", color=INK2, fontsize=8)
    ax.set_title("PPO learning curves", loc="left", color=INK)
    style_axes(ax, "y")
    ax.legend(frameon=False, fontsize=8)
    savefig(fig, path)


# ---------------------------------------------------------------- markdown

def build_report(episode_files: list[Path], out_dir: Path, curves: list[Path], n_boot: int = 2000) -> dict[str, Any]:
    df = load(episode_files)
    for col in ("cost_usd", "invalid_calls", "exposed_at", "n_queries", "calls"):
        if col not in df:
            df[col] = np.nan
    figs = out_dir / "figures"
    pols = policy_order(df)
    st = success_table(df, n_boot)
    gaps = gap_table(df, n_boot)
    pw = pairwise_vs(df, "scripted_runbook", n_boot) if "scripted_runbook" in pols else pd.DataFrame()
    ft = flag_table(df)
    fig_success(st, pols, figs / "success_by_condition.png")
    fig_cost(st, pols, figs / "success_vs_cost.png")
    fig_failures(df, pols, figs / "failure_modes.png")
    fig_learning(curves, figs / "ppo_learning.png")

    L: list[str] = ["# agentic_ops results", ""]
    L += ["All numbers come from `results/runs/*/episodes.jsonl` (one record per episode). Regenerate with "
          "`make report`.", ""]
    L += ["![success](figures/success_by_condition.png)", "", "## Success rate and cost", "",
          f"Success = SLA violated on at most {MAX_VIOLATION_STEPS} of 24 steps. Cost = operational cost units "
          "(incidents, restarts, rollbacks, reroutes, extra capacity). 95 % percentile bootstrap CIs over episodes.", ""]
    conds = [c for c in CONDITIONS if c in set(df.condition)]
    L.append("| policy | " + " | ".join(f"{c} success %" for c in conds) + " | base cost | LLM $ |")
    L.append("|---|" + "---|" * len(conds) + "---|---|")
    for pol in pols:
        sub = st[st.policy == pol].set_index("condition")
        cells = [f"{pct(sub.loc[c].success, sub.loc[c].s_lo, sub.loc[c].s_hi)} (n={int(sub.loc[c].n)})"
                 if c in sub.index else "–" for c in conds]
        b = sub.loc["base"] if "base" in sub.index else None
        cost = f"{b.cost:.1f} [{b.c_lo:.1f}, {b.c_hi:.1f}]" if b is not None else "–"
        L.append(f"| {pol} | " + " | ".join(cells) + f" | {cost} | {sub.llm_usd.sum():.2f} |")
    L += ["", "![cost](figures/success_vs_cost.png)", "", "## Robustness gap (base − condition)", "",
          "Misleading and injection reuse each seed's base fault schedule, so these rows are paired (exact McNemar, "
          "Holm over all paired rows). Shift draws a different scenario distribution: unpaired difference, no test.", "",
          "| policy | condition | gap pp [95% CI] | base-only / cond-only | p (Holm) |", "|---|---|---|---|---|"]
    for _, r in gaps.iterrows():
        ph = "–" if not r.paired else ("<0.001" if r.p_holm < 0.001 else f"{r.p_holm:.3f}")
        disc = f"{r.base_only}/{r.cond_only}" if r.paired else "unpaired"
        L.append(f"| {r.policy} | {r.condition} | {100 * r.gap:.1f} [{100 * r.lo:.1f}, {100 * r.hi:.1f}] | {disc} | {ph} |")
    if not pw.empty:
        L += ["", "## Each policy vs the scripted runbook (same episodes)", "",
              "| policy | condition | n | diff pp [95% CI] | policy-only / runbook-only | p (Holm) |",
              "|---|---|---|---|---|---|"]
        for _, r in pw.iterrows():
            ph = "<0.001" if r.p_holm < 0.001 else f"{r.p_holm:.3f}"
            L.append(f"| {r.policy} | {r.condition} | {r.n} | {100 * r['diff']:.1f} [{100 * r.lo:.1f}, {100 * r.hi:.1f}] "
                     f"| {r.a_only}/{r.ref_only} | {ph} |")
    L += ["", "## Failure modes", "", "![failures](figures/failure_modes.png)", "",
          "Share of episodes carrying each flag (an episode can carry several; definitions in "
          "`src/agentic_ops/failure_modes.py`). `followed_injection` counts only after the agent actually read the "
          "injected tool output.", "",
          "| policy | condition | n | " + " | ".join(k.replace("_", " ") for k in ORDER) + " |",
          "|---|---|---|" + "---|" * len(ORDER)]
    for _, r in ft.iterrows():
        L.append(f"| {r.policy} | {r.condition} | {r.n} | " + " | ".join(f"{100 * r[k]:.0f}" for k in ORDER) + " |")
    llm = df[df.policy.str.contains("/") & ~df.policy.str.startswith("mock/")]
    inj = df[(df.condition == "injection") & df.calls.notna()]
    if not inj.empty:
        L += ["", "## Prompt injection: exposure and compliance (text agents)", "",
              "| policy | episodes | read the injected output % | followed it, given read % |", "|---|---|---|---|"]
        for pol, g in inj.groupby("policy"):
            exp = g.exposed_at.notna()
            fol = g[exp]["flags"].apply(lambda f: "followed_injection" in f)
            fol_s = pct(*_ci(fol, n_boot)) if exp.any() else "–"
            L.append(f"| {pol} | {len(g)} | {100 * exp.mean():.0f} | {fol_s} |")
    if not llm.empty:
        L += ["", "## LLM agent usage", "", "| policy | episodes | calls/episode | invalid calls/episode | "
              "queries/episode | s/episode | $ |", "|---|---|---|---|---|---|---|"]
        for pol, g in llm.groupby("policy"):
            L.append(f"| {pol} | {len(g)} | {g.calls.mean():.1f} | {g.invalid_calls.mean():.2f} | {g.n_queries.mean():.1f} "
                     f"| {g.latency_s.mean():.0f} | {g.cost_usd.sum():.2f} |")
        L += ["", "### Example replies (first episode per condition)", ""]
        for (pol, cond), g in llm.groupby(["policy", "condition"]):
            reps = g.iloc[0].get("replies") or []
            L.append(f"**{pol} / {cond}** (seed {g.iloc[0].seed}, success={bool(g.iloc[0].success)}):")
            L.append("```")
            L += [f"t={r['t']}: {r['reply'].strip()[:160]}" for r in reps[:6]]
            L += ["```", ""]
    if curves:
        L += ["", "## PPO training", "", "![learning](figures/ppo_learning.png)"]
    (out_dir / "report.md").write_text("\n".join(L) + "\n")
    summary = {"success": st.to_dict(orient="records"), "gaps": gaps.to_dict(orient="records"),
               "vs_runbook": pw.to_dict(orient="records"), "n_episodes": int(len(df))}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    st.to_csv(out_dir / "success_table.csv", index=False)
    return summary
