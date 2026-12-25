"""Figures for the physics_ml notebooks; each returns the figure."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from core import viz_style as vs

# fixed order: the physics reference in ink, the rest in palette order
_STRATEGY_STYLE = {"physics": (vs.INK_PRIMARY, "--"), "mlp": (vs.INK_MUTED, "-"),
                   "scalar": (vs.SERIES["stratiform"], "-"),
                   "gate": (vs.SERIES["convective"], "-"),
                   "fc": (vs.SERIES["frontal"], "-"),
                   "residual": (vs.STATUS_CRITICAL, "-")}


def mixing_vs_noise(table: pd.DataFrame, strategies=("physics", "mlp", "scalar",
                                                     "gate", "fc", "residual")):
    """Test MSE (mean and 1 s.d. over repeats) against noise, one panel per frequency."""
    freqs = sorted(table.freq_ghz.unique())
    fig, axes = plt.subplots(1, len(freqs), figsize=(4.2 * len(freqs), 3.6),
                             squeeze=False, sharex=True)
    stats = table.groupby(["freq_ghz", "noise_db"])[list(strategies)].agg(["mean", "std"])
    for ax, f in zip(axes[0], freqs):
        s = stats.loc[f]
        for name in strategies:
            color, ls = _STRATEGY_STYLE[name]
            m, sd = s[(name, "mean")], s[(name, "std")]
            ax.plot(s.index, m, color=color, ls=ls, lw=1.8, label=name)
            ax.fill_between(s.index, m - sd, m + sd, color=color, alpha=0.12, lw=0)
        ax.set(title=f"{f:g} GHz", xlabel="noise σ (dB)")
    axes[0][0].set_ylabel("test MSE (mm/h)²")
    axes[0][-1].legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    return fig


def weights_vs_noise(table: pd.DataFrame):
    """Fitted blend weight on the physics branch against noise, per frequency."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    colors = list(vs.SERIES.values()) + [vs.INK_MUTED]
    for ax, col, title in zip(axes, ("scalar_weight", "gate_weight_mean"),
                              ("scalar weight w*", "gate weight, mean over test")):
        g = table.groupby(["freq_ghz", "noise_db"])[col].agg(["mean", "std"])
        for f, c in zip(sorted(table.freq_ghz.unique()), colors):
            s = g.loc[f]
            ax.plot(s.index, s["mean"], color=c, label=f"{f:g} GHz")
            ax.fill_between(s.index, s["mean"] - s["std"], s["mean"] + s["std"],
                            color=c, alpha=0.12, lw=0)
        ax.set(title=title, xlabel="noise σ (dB)", ylim=(-0.05, 1.05))
    axes[0].set_ylabel("weight on physics")
    axes[1].legend()
    fig.tight_layout()
    return fig


def training_histories(results: dict, itu: tuple):
    """Loss, gate weight and learned (k, alpha) per epoch, staged vs joint."""
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.5))
    colors = {"staged": vs.SERIES["stratiform"], "joint": vs.SERIES["convective"]}
    for method, r in results.items():
        h, c = r["history"], colors[method]
        x = np.arange(1, len(h["val_loss"]) + 1)
        axes[0].plot(x, h["val_loss"], color=c, label=method)
        axes[1].plot(x, h["gate"], color=c)
        axes[2].plot(x, h["k"], color=c)
        axes[3].plot(x, h["alpha"], color=c)
    for ax, value in zip(axes[2:], itu):
        ax.axhline(value, color=vs.INK_MUTED, ls="--", lw=1, label="ITU-R")
    for ax, title in zip(axes, ("validation loss", "gate (1 = physics)", "learned k",
                                "learned α")):
        ax.set(title=title, xlabel="epoch")
    axes[1].set_ylim(0, 1)
    axes[0].legend()
    axes[2].legend()
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ robustness
_MODEL_STYLE = {"power law": (vs.INK_PRIMARY, "--"), "GRU": (vs.INK_MUTED, "-"),
                "hybrid": (vs.SERIES["stratiform"], "-"),
                "hybrid + augmentation": (vs.SERIES["convective"], "-"),
                "hybrid + adversarial training": (vs.SERIES["frontal"], "-")}


def _curves(ax, t: pd.DataFrame, x: str, y: str, models, clean: pd.Series | None = None):
    """Mean over seeds, with the range between seeds shaded; ``clean`` adds the point at zero."""
    for name in models:
        color, ls = _MODEL_STYLE[name]
        g = t[t.model == name].groupby(x)[y].agg(["mean", "min", "max"])
        if clean is not None:
            g.loc[0.0] = [clean[name]] * 3
            g = g.sort_index()
        ax.plot(g.index, g["mean"], color=color, ls=ls, lw=1.8, marker="o", ms=4, label=name)
        ax.fill_between(g.index, g["min"], g["max"], color=color, alpha=0.12, lw=0)


def _legend_below(fig, ax, ncol):
    h, lab = ax.get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=ncol, frameon=False, fontsize=9)


def corruption_curves(table: pd.DataFrame, kinds, y="rmse", ylabel="RMSE (mm/h)", ncols=4):
    """One panel per corruption, all models, error against severity. Same y axis throughout."""
    clean = table[table.corruption == "clean"].groupby("model")[y].mean()
    nrows = -(-len(kinds) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 2.7 * nrows), sharey=True, squeeze=False)
    for ax, kind in zip(axes.flat, kinds):
        _curves(ax, table[table.corruption == kind], "level", y, _MODEL_STYLE, clean)
        ax.set_title(kind.replace("_", " "), fontsize=10)
        ax.set_xlabel("fraction lost" if kind == "missing" else "level (dB)")
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel)
    for ax in axes.flat[len(kinds):]:
        ax.axis("off")
    fig.tight_layout()
    _legend_below(fig, axes[0][0], 5)
    return fig


def attack_curves(table: pd.DataFrame, y="hidden", ylabel="share of rain hidden",
                  attacks=("random", "lowered", "PGD, hide rain")):
    """One panel per attack at the same budgets, so the panels can be compared directly."""
    fig, axes = plt.subplots(1, len(attacks), figsize=(3.8 * len(attacks), 3.2), sharey=True, squeeze=False)
    for ax, a in zip(axes[0], attacks):
        _curves(ax, table[table.attack == a], "eps_db", y, _MODEL_STYLE)
        ax.set(title=a, xlabel="largest change per sample (dB)")
    axes[0][0].set_ylabel(ylabel)
    fig.tight_layout()
    _legend_below(fig, axes[0][0], 5)
    return fig


def attacked_window(rain, x, x_adv, before: float, after: float):
    """One window: the true rain, the reported signal before and after the attack."""
    t = np.arange(-len(x) + 1, 1)
    fig, (a, b) = plt.subplots(2, 1, figsize=(8, 4.2), sharex=True, height_ratios=(1, 1.6))
    a.plot(t, rain, color=vs.INK_PRIMARY, lw=1.6)
    a.set(ylabel="true rain\n(mm/h)")
    b.plot(t, x, color=vs.SERIES["stratiform"], label=f"reported: hybrid reads {before:.1f} mm/h")
    b.plot(t, x_adv, color=vs.SERIES["convective"], label=f"attacked: hybrid reads {after:.1f} mm/h")
    b.set(ylabel="attenuation (dB)", xlabel="minutes before the estimate")
    b.legend(fontsize=9)
    fig.tight_layout()
    return fig
