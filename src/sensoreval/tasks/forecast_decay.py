"""Forecast the attenuation tail after rain stops, given a stated exponential-relaxation prior."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..core import Answer, Column, Item, Scalar
from .base import TaskFamily, answer_from_canonical, canon_col, canon_scalar

N_OBS = 7
DT_MIN = 10.0


class ForecastDecay(TaskFamily):
    name = "forecast_decay"
    description = "Forecast attenuation h minutes ahead under a stated exponential-decay prior."

    def sample_params(self, rng: np.random.Generator, index: int, regime: str = "base") -> dict[str, Any]:
        if regime == "shift":
            tau = float(rng.uniform(150, 300))
            horizon = float(rng.choice([180.0, 240.0, 300.0]))
        else:
            tau = float(rng.uniform(20, 60))
            horizon = float(rng.choice([20.0, 30.0, 40.0, 60.0]))
        return {"tau": round(tau, 1), "horizon": horizon, "a0": float(rng.uniform(2.0, 8.0)),
                "baseline": float(round(rng.uniform(-1.0, 1.0), 2)), "sigma": float(rng.uniform(0.02, 0.06)),
                "gain": 1.0}

    def build(self, params: dict[str, Any], noise_seed: int, *, item_id: str, base_id: str, seed: int,
              variant: str, regime: str) -> Item:
        p, g = params, params["gain"]
        rng = np.random.default_rng(noise_seed)
        t = np.arange(N_OBS) * DT_MIN
        clean = p["baseline"] + p["a0"] * np.exp(-t / p["tau"])
        obs = (clean + rng.normal(0, p["sigma"], N_OBS)) * g
        t_target = t[-1] + p["horizon"]
        truth = g * (p["baseline"] + p["a0"] * np.exp(-t_target / p["tau"]))
        excursion = g * p["a0"] * np.exp(-t[-1] / p["tau"])
        item = Item(
            item_id=item_id, family=self.name, base_id=base_id, seed=seed, variant=variant,
            source="synthetic", regime=regime,
            intro=("Rain stopped at time 0 on a microwave link. Physical prior (wet-antenna drying): after rain "
                   "stops, the {n:att} relaxes exponentially toward the dry {n:base} with the "
                   "{n:tau} given below, i.e. {n:att}(t) = {n:base} + c * exp(-t / {n:tau}) for an unknown c."),
            question=("Using the prior and the data, forecast the {n:att} at {v:horizon} {u:horizon} after the "
                      "last observation. Give the value in {u:answer}."),
            columns=(
                Column("t", tuple(t), "min", "time since rain stopped"),
                Column("att", tuple(np.round(obs, 3)), "dB", "attenuation"),
            ),
            scalars=(
                Scalar("base", round(g * p["baseline"], 3), "dB", "baseline"),
                Scalar("tau", p["tau"], "min", "time constant"),
                Scalar("horizon", p["horizon"], "min", "forecast horizon"),
            ),
            answer=Answer("number", round(float(truth), 4), unit="dB", rel_tol=0.0,
                          abs_tol=round(float(max(0.15 * abs(excursion), 0.05 * abs(g))), 4)),
            metadata={"link_id": f"L{noise_seed % 9000 + 1000}"}, params=params, noise_seed=noise_seed,
        )
        return item

    def counterfactual_params(self, params: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
        p = dict(params)
        p["tau"] = round(params["tau"] * (2.5 if params["tau"] < 100 else 0.35), 1)
        return p

    def solve(self, item: Item) -> float:
        t, y = canon_col(item, "t"), canon_col(item, "att")
        b, tau, h = canon_scalar(item, "base"), canon_scalar(item, "tau"), canon_scalar(item, "horizon")
        x = np.exp(-t / tau)
        c = float(np.dot(x, y - b) / np.dot(x, x))
        return answer_from_canonical(item, b + c * np.exp(-(t[-1] + h) / tau))

    def wrong_hint(self, item: Item, rng: np.random.Generator) -> tuple[str, float]:
        # persistence forecast (last value) is the classic wrong-but-plausible answer
        last = float(item.column("att").values[-1])
        a = item.answer
        if a.is_correct(last):
            last = float(a.value) + 3 * max(a.abs_tol, 0.1)
        return "nowcast_reference_value", round(last, 3)

    def prior_guess(self) -> float:
        return 0.0
