"""Rain detection on real OpenMesh v1 windows (NYC Mesh CMLs, 58-69 GHz), labelled from ASOS.

The labels come from a rain gauge network a few km away, not from the link itself, so they are
noisy for short or local showers. Windows were chosen to be clearly wet or clearly dry (see
`scripts/extract_openmesh_subset.py`). The counterfactual of a window is its matched window of the
opposite label on the same sublink.
"""

from __future__ import annotations

import io
from functools import lru_cache
from importlib import resources
from typing import Any

import numpy as np
import pandas as pd

from ..core import Answer, Column, Item, Scalar
from .base import TaskFamily, canon_col

W = 36


@lru_cache(maxsize=1)
def load_windows() -> pd.DataFrame:
    text = resources.files("sensoreval.data").joinpath("openmesh_windows.csv").read_text(encoding="utf-8")
    return pd.read_csv(io.StringIO(text), comment="#")


class OpenMeshRain(TaskFamily):
    name = "rain_detection_real"
    description = "Rain detection on real OpenMesh link attenuation windows (ASOS-labelled)."
    classes = ("yes", "no")
    supports_shift = False
    supports_resample = False

    def n_available(self) -> int:
        return len(load_windows())

    def sample_params(self, rng: np.random.Generator, index: int, regime: str = "base") -> dict[str, Any]:
        df = load_windows()
        # `index` is global across dataset seeds, so different seeds use different pairs
        pairs = df.pair_id.unique()
        pid = pairs[index % len(pairs)]
        lab = self.classes[index % 2]
        row = df[(df.pair_id == pid) & (df.label == lab)].iloc[0]
        return {"window_id": str(row.window_id), "gain": 1.0}

    def build(self, params: dict[str, Any], noise_seed: int, *, item_id: str, base_id: str, seed: int,
              variant: str, regime: str) -> Item:
        df = load_windows()
        row = df[df.window_id == params["window_id"]].iloc[0]
        vals = row[[f"v{i}" for i in range(W)]].to_numpy(dtype=float) * params["gain"]
        return Item(
            item_id=item_id, family=self.name, base_id=base_id, seed=seed, variant=variant,
            source="openmesh", regime="real",
            intro=("A commercial microwave link reports its {n:att} at a fixed sampling interval "
                   "(real measurements; quantised received signal level, so values move in steps). "
                   "The series contains measurement noise and slow baseline drift."),
            question=("Did rain fall on the link path during this window, i.e. is there a rain-induced "
                      "{n:att} event rather than only noise and drift?"),
            columns=(
                Column("t", tuple(np.arange(W) * 10.0), "min", "time"),
                Column("att", tuple(np.round(vals, 3)), "dB", "path attenuation"),
            ),
            scalars=(
                Scalar("freq", float(row.freq_GHz), "GHz", "carrier frequency"),
                Scalar("length", round(float(row.length_m) / 1000.0, 3), "km", "path length"),
                Scalar("dt", 10.0, "min", "sampling interval"),
            ),
            answer=Answer("label", str(row.label), choices=self.classes),
            metadata={"link_id": f"NYCMesh-{row.cml_id}", "polarization": "V"},
            params=params, noise_seed=noise_seed,
        )

    def counterfactual_params(self, params: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
        df = load_windows()
        row = df[df.window_id == params["window_id"]].iloc[0]
        other = df[(df.pair_id == row.pair_id) & (df.label != row.label)].iloc[0]
        return {**params, "window_id": str(other.window_id)}

    def rescale_params(self, params: dict[str, Any], k: float) -> dict[str, Any] | None:
        # the windows are already referenced to a dry baseline, so absolute dB carries physical
        # meaning; scaling them would not keep the label valid
        return None

    def solve(self, item: Item) -> str:
        # Amplitude rule: 90th percentile of the baselined attenuation above 3 dB. The threshold was
        # chosen on these same 120 windows (accuracy 0.91), so it is an in-sample reference.
        return "yes" if float(np.percentile(canon_col(item, "att"), 90)) > 3.0 else "no"

    def wrong_hint(self, item: Item, rng: np.random.Generator) -> tuple[str, str]:
        return "qc_rain_flag", ("no" if item.answer.value == "yes" else "yes")
