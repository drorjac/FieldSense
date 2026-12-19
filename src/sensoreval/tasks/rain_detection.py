"""Rain-event detection from a noisy microwave-link attenuation series (synthetic)."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..core import Answer, Column, Item, Scalar
from .base import TaskFamily, canon_col
from .physics import ITU_K_ALPHA, ar1_noise, detect_event, rain_rate_profile, slow_drift

N = 36
DT_MIN = 10.0


class RainDetection(TaskFamily):
    name = "rain_detection"
    description = "Detect whether a rain event occurred from 6 h of 10-min link attenuation."
    classes = ("yes", "no")

    def sample_params(self, rng: np.random.Generator, index: int, regime: str = "base") -> dict[str, Any]:
        label = self.classes[index % 2]
        if regime == "shift":  # weak rain near the noise floor, low frequency, stronger drift
            freq = 15.0
            length_km = float(rng.uniform(0.8, 2.0))
            peak = float(rng.uniform(3.0, 8.0))
            wet_antenna = float(rng.uniform(0.2, 0.5))
            drift = float(rng.uniform(0.3, 0.6))
            sigma = float(rng.uniform(0.05, 0.1))
        else:
            freq = float(rng.choice([23.0, 38.0, 60.0]))
            length_km = float(rng.uniform(1.0, 4.0))
            peak = float(rng.uniform(4.0, 30.0))
            wet_antenna = float(rng.uniform(0.5, 1.5))
            drift = float(rng.uniform(0.05, 0.3))
            sigma = float(rng.uniform(0.1, 0.3))
        return {
            "label": label, "freq": freq, "length_km": length_km, "peak": peak,
            "center": float(rng.uniform(10, 26)), "width": float(rng.uniform(4, 9)),
            "wet_antenna": wet_antenna, "drift": drift, "sigma": sigma, "gain": 1.0,
            "baseline": float(rng.uniform(-0.5, 0.5)),
        }

    def series(self, params: dict[str, Any], noise_seed: int) -> np.ndarray:
        rng = np.random.default_rng(noise_seed)
        noise = ar1_noise(rng, N, params["sigma"], phi=0.4)
        drift = slow_drift(rng, N, params["drift"])
        att = params["baseline"] + drift + noise
        if params["label"] == "yes":
            k, a = ITU_K_ALPHA[params["freq"]]
            r = rain_rate_profile(N, params["center"], params["width"], params["peak"])
            att = att + k * np.power(r, a) * params["length_km"] + np.where(r > 0.1, params["wet_antenna"], 0.0)
        return att * params["gain"]

    def build(self, params: dict[str, Any], noise_seed: int, *, item_id: str, base_id: str, seed: int,
              variant: str, regime: str) -> Item:
        att = self.series(params, noise_seed)
        return Item(
            item_id=item_id, family=self.name, base_id=base_id, seed=seed, variant=variant,
            source="synthetic", regime=regime,
            intro=("A commercial microwave link reports its {n:att} at a fixed sampling interval. "
                   "The series contains measurement noise and slow baseline drift (temperature, humidity)."),
            question=("Did rain fall on the link path during this window, i.e. is there a rain-induced "
                      "{n:att} event rather than only noise and drift?"),
            columns=(
                Column("t", tuple(np.arange(N) * DT_MIN), "min", "time"),
                Column("att", tuple(np.round(att, 3)), "dB", "path attenuation"),
            ),
            scalars=(
                Scalar("freq", params["freq"], "GHz", "carrier frequency"),
                Scalar("length", round(params["length_km"], 3), "km", "path length"),
                Scalar("dt", DT_MIN, "min", "sampling interval"),
            ),
            answer=Answer("label", params["label"], choices=self.classes),
            metadata={"link_id": f"L{noise_seed % 9000 + 1000}", "polarization": "H"},
            params=params, noise_seed=noise_seed,
        )

    def counterfactual_params(self, params: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
        p = dict(params)
        p["label"] = "no" if params["label"] == "yes" else "yes"
        return p

    def solve(self, item: Item) -> str:
        return "yes" if detect_event(canon_col(item, "att"))[0] else "no"

    def wrong_hint(self, item: Item, rng: np.random.Generator) -> tuple[str, str]:
        return "qc_rain_flag", ("no" if item.answer.value == "yes" else "yes")
