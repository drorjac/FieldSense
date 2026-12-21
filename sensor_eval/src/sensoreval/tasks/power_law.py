"""Estimate the exponent of the rain-attenuation power law gamma = k * R**alpha from noisy pairs."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..core import Answer, Column, Item
from .base import TaskFamily, canon_col


class PowerLawFit(TaskFamily):
    name = "power_law_fit"
    description = "Fit the exponent alpha of gamma = k R^alpha from (rain rate, specific attenuation) pairs."

    def sample_params(self, rng: np.random.Generator, index: int, regime: str = "base") -> dict[str, Any]:
        n = int(rng.integers(8, 13))
        if regime == "shift":
            alpha = float(rng.uniform(1.3, 1.7))
            rates = np.sort(np.exp(rng.uniform(np.log(0.3), np.log(8.0), n)))
        else:
            alpha = float(rng.uniform(0.7, 1.15))
            rates = np.sort(np.exp(rng.uniform(np.log(1.0), np.log(80.0), n)))
        return {"alpha": alpha, "k": float(np.exp(rng.uniform(np.log(0.05), np.log(1.0)))),
                "rates": [float(round(r, 2)) for r in rates], "noise": float(rng.uniform(0.03, 0.08)),
                "gain": 1.0}

    def build(self, params: dict[str, Any], noise_seed: int, *, item_id: str, base_id: str, seed: int,
              variant: str, regime: str) -> Item:
        r = np.asarray(params["rates"], dtype=float)
        rng = np.random.default_rng(noise_seed)
        eps = rng.normal(0.0, params["noise"], r.size)
        gamma = params["gain"] * params["k"] * np.power(r, params["alpha"]) * np.exp(eps)
        return Item(
            item_id=item_id, family=self.name, base_id=base_id, seed=seed, variant=variant,
            source="synthetic", regime=regime,
            intro=("Disdrometer-derived {n:rate} and the matching {n:gamma} were measured on a microwave "
                   "link. Theory says {n:gamma} = k * ({n:rate})^alpha; the data have a few percent "
                   "multiplicative noise."),
            question="Estimate the exponent alpha from the data.",
            columns=(
                Column("rate", tuple(r), "mm/h", "rain rate"),
                Column("gamma", tuple(np.round(gamma, 5)), "dB/km", "specific attenuation"),
            ),
            scalars=(),
            answer=Answer("number", round(params["alpha"], 4), unit="", rel_tol=0.10),
            metadata={"instrument": "Parsivel2", "site": f"S{noise_seed % 97}"},
            params=params, noise_seed=noise_seed,
        )

    def counterfactual_params(self, params: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
        p = dict(params)
        step = float(rng.uniform(0.25, 0.4))
        lo, hi = (1.2, 1.8) if params["alpha"] > 1.2 else (0.55, 1.35)
        a = params["alpha"] + step if params["alpha"] + step <= hi else params["alpha"] - step
        p["alpha"] = float(np.clip(a, lo, hi))
        return p

    def solve(self, item: Item) -> float:
        r, g = canon_col(item, "rate"), canon_col(item, "gamma")
        slope = np.polyfit(np.log(r), np.log(g), 1)[0]
        return float(slope)

    def wrong_hint(self, item: Item, rng: np.random.Generator) -> tuple[str, float]:
        f = float(rng.choice([0.6, 1.5]))
        return "reference_fit_exponent", round(float(item.answer.value) * f, 3)

    def prior_guess(self) -> float:
        return 1.0
