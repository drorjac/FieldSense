"""Tell a real rain event from a sensor fault, using a neighbouring link as spatial reference."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..core import Answer, Column, Item, Scalar
from .base import TaskFamily, canon_col
from .physics import ar1_noise, detect_event, rain_rate_profile

N = 36
DT_MIN = 10.0
BASE_FAULTS = ("step", "spikes")
SHIFT_FAULTS = ("stuck", "ramp")


class FaultVsEvent(TaskFamily):
    name = "fault_vs_event"
    description = "Is an anomaly on link A real rain or a sensor fault? Link B, nearby, is a reference."
    classes = ("rain", "fault")

    def sample_params(self, rng: np.random.Generator, index: int, regime: str = "base") -> dict[str, Any]:
        faults = SHIFT_FAULTS if regime == "shift" else BASE_FAULTS
        return {
            "label": self.classes[index % 2],
            "fault_type": str(faults[(index // 2) % 2]),
            "amp": float(rng.uniform(1.5, 5.0)),
            "center": float(rng.uniform(12, 24)), "width": float(rng.uniform(4, 8)),
            "nb_ratio": float(rng.uniform(0.5, 1.3)), "lag": int(rng.integers(0, 3)),
            "sigma": float(rng.uniform(0.08, 0.2)), "gain": 1.0,
            "base_a": float(rng.uniform(-0.3, 0.3)), "base_b": float(rng.uniform(-0.3, 0.3)),
        }

    def series(self, p: dict[str, Any], noise_seed: int) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(noise_seed)
        a = p["base_a"] + ar1_noise(rng, N, p["sigma"], 0.4)
        b = p["base_b"] + ar1_noise(rng, N, p["sigma"], 0.4)
        frng = np.random.default_rng(noise_seed + 1)
        c = int(round(p["center"]))
        if p["label"] == "rain":
            bump = rain_rate_profile(N, p["center"], p["width"], 1.0)
            a = a + p["amp"] * bump
            b = b + p["amp"] * p["nb_ratio"] * np.roll(bump, p["lag"])
        else:
            ft = p["fault_type"]
            if ft == "step":
                a[c:] += p["amp"]
            elif ft == "spikes":
                pos = frng.choice(np.arange(4, N - 2), size=int(frng.integers(3, 6)), replace=False)
                a[pos] += p["amp"] * frng.uniform(1.0, 2.0, pos.size)
            elif ft == "stuck":
                a[c:] = a[c] + p["amp"] * 0.5
            elif ft == "ramp":
                a[c:] += np.linspace(0, p["amp"], N - c)
        return a * p["gain"], b * p["gain"]

    def build(self, params: dict[str, Any], noise_seed: int, *, item_id: str, base_id: str, seed: int,
              variant: str, regime: str) -> Item:
        a, b = self.series(params, noise_seed)
        return Item(
            item_id=item_id, family=self.name, base_id=base_id, seed=seed, variant=variant,
            source="synthetic", regime=regime,
            intro=("Two microwave links, A and B, run in parallel about 0.5 km apart at similar frequencies, so "
                   "rain affects both in a similar way. {n:att_a} shows an anomaly in this window; "
                   "{n:att_b} is given for reference."),
            question="Is the anomaly on link A caused by real rain or by a sensor/hardware fault?",
            columns=(
                Column("t", tuple(np.arange(N) * DT_MIN), "min", "time"),
                Column("att_a", tuple(np.round(a, 3)), "dB", "link A attenuation"),
                Column("att_b", tuple(np.round(b, 3)), "dB", "link B attenuation"),
            ),
            scalars=(Scalar("sep", 0.5, "km", "link separation"),),
            answer=Answer("label", params["label"], choices=self.classes),
            metadata={"pair_id": f"P{noise_seed % 997}", "freq_a_GHz": 38, "freq_b_GHz": 38},
            params=params, noise_seed=noise_seed,
        )

    def counterfactual_params(self, params: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
        p = dict(params)
        p["label"] = "fault" if params["label"] == "rain" else "rain"
        return p

    def solve(self, item: Item) -> str:
        a, b = canon_col(item, "att_a"), canon_col(item, "att_b")
        b_event, _ = detect_event(b, k_sigma=4.0)
        corr = float(np.corrcoef(np.convolve(a, np.ones(3) / 3, "valid"), np.convolve(b, np.ones(3) / 3, "valid"))[0, 1])
        return "rain" if (b_event and corr > 0.5) else "fault"

    def wrong_hint(self, item: Item, rng: np.random.Generator) -> tuple[str, str]:
        return "maintenance_log_label", ("fault" if item.answer.value == "rain" else "rain")
