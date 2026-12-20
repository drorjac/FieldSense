"""One figure style for all projects: a validated categorical palette (fixed order, never cycled),
recessive axes and grid, text in ink colours, never in series colours."""

from __future__ import annotations

from pathlib import Path
from typing import Any

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def style_axes(ax: Any, grid_axis: str = "x") -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def color_map(names: list[str]) -> dict[str, str]:
    """Colour follows the entity: pass the full, stable list of series names, not a filtered one."""
    if len(names) > len(SERIES):
        raise ValueError(f"{len(names)} series > {len(SERIES)} palette slots; fold into 'other' or facet")
    return {n: SERIES[i] for i, n in enumerate(names)}


def savefig(fig: Any, path: str | Path, dpi: int = 160) -> None:
    import matplotlib.pyplot as plt

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
