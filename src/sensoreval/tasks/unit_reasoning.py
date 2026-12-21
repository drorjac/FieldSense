"""Unit and dimensional reasoning about link and rain quantities."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..core import Answer, Column, Item, Scalar
from .base import TaskFamily, answer_from_canonical, canon_col, canon_scalar

SUBTYPES = ("path_att", "accum", "mean_rate", "spec_att")


class UnitReasoning(TaskFamily):
    name = "unit_reasoning"
    description = "Compute a link/rain quantity from inputs in mixed units; answer in a stated unit."

    def sample_params(self, rng: np.random.Generator, index: int, regime: str = "base") -> dict[str, Any]:
        sub = SUBTYPES[index % len(SUBTYPES)]
        shift = regime == "shift"
        p: dict[str, Any] = {"subtype": sub, "gain": 1.0}
        if sub == "path_att":
            p["gamma"] = float(rng.uniform(5, 25) if shift else rng.uniform(0.2, 6.0))
            p["length_m"] = float(rng.uniform(40, 150) if shift else rng.uniform(500, 6000))
        elif sub == "accum":
            p["rates"] = [float(round(x, 1)) for x in (rng.uniform(80, 220, 6) if shift else rng.uniform(0, 30, 6))]
            p["dt_min"] = float(rng.choice([1.0, 2.0]) if shift else rng.choice([5.0, 10.0, 15.0]))
        elif sub == "mean_rate":
            p["depth"] = float(rng.uniform(20, 60) if shift else rng.uniform(0.5, 15))
            p["dur_min"] = float(rng.uniform(3, 8) if shift else rng.uniform(20, 180))
        else:
            p["att_db"] = float(rng.uniform(0.3, 1.5) if shift else rng.uniform(1, 20))
            p["length_m"] = float(rng.uniform(15000, 40000) if shift else rng.uniform(500, 6000))
        return p

    @staticmethod
    def truth(p: dict[str, Any]) -> tuple[float, str]:
        g = p["gain"]
        sub = p["subtype"]
        if sub == "path_att":
            return g * p["gamma"] * p["length_m"] / 1000.0, "dB"
        if sub == "accum":
            return g * float(np.sum(p["rates"])) * p["dt_min"] / 60.0, "mm"
        if sub == "mean_rate":
            return g * p["depth"] / (p["dur_min"] / 60.0), "mm/h"
        return g * p["att_db"] / (p["length_m"] / 1000.0), "dB/km"

    def build(self, params: dict[str, Any], noise_seed: int, *, item_id: str, base_id: str, seed: int,
              variant: str, regime: str) -> Item:
        p, g = params, params["gain"]
        sub = p["subtype"]
        value, unit = self.truth(p)
        cols: tuple[Column, ...] = ()
        sc: tuple[Scalar, ...]
        if sub == "path_att":
            intro = "A microwave link has a uniform {n:gamma} along its path."
            q = "What is the total path attenuation in {u:answer}?"
            sc = (Scalar("gamma", round(g * p["gamma"], 4), "dB/km", "specific attenuation"),
                  Scalar("length", round(p["length_m"], 1), "m", "path length"))
        elif sub == "accum":
            intro = "A rain gauge reports the {n:rate} averaged over consecutive intervals of {v:dt} {u:dt}."
            q = "What is the total rain depth over the whole record, in {u:answer}?"
            sc = (Scalar("dt", p["dt_min"], "min", "interval length"),)
            cols = (Column("rate", tuple(round(g * r, 3) for r in p["rates"]), "mm/h", "rain rate"),)
        elif sub == "mean_rate":
            intro = "A storm deposited a {n:depth} over a {n:dur}."
            q = "What was the mean rain rate in {u:answer}?"
            sc = (Scalar("depth", round(g * p["depth"], 3), "mm", "rain depth"),
                  Scalar("dur", round(p["dur_min"], 2), "min", "duration"))
        else:
            intro = "A rain event caused a {n:att} on a link of known {n:length}."
            q = "What is the specific (per-unit-length) attenuation in {u:answer}?"
            sc = (Scalar("att", round(g * p["att_db"], 4), "dB", "total path attenuation"),
                  Scalar("length", round(p["length_m"], 1), "m", "path length"))
        # recompute truth from the rounded displayed inputs so the item is exactly solvable
        item = Item(
            item_id=item_id, family=self.name, base_id=base_id, seed=seed, variant=variant,
            source="synthetic", regime=regime, intro=intro, question=q, columns=cols, scalars=sc,
            answer=Answer("number", value, unit=unit, rel_tol=0.02),
            metadata={"case": f"U{noise_seed % 991}"}, params=params, noise_seed=noise_seed,
        )
        return item.with_(answer=Answer("number", round(self.solve(item), 6), unit=unit, rel_tol=0.02))

    def counterfactual_params(self, params: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
        p = dict(params)
        sub = p["subtype"]
        if sub == "path_att":
            p["gamma"] = params["gamma"] * float(rng.uniform(1.6, 2.5))
        elif sub == "accum":
            p["rates"] = [round(r * float(rng.uniform(1.6, 2.5)), 1) for r in params["rates"]]
        elif sub == "mean_rate":
            p["depth"] = params["depth"] * float(rng.uniform(1.6, 2.5))
        else:
            p["att_db"] = params["att_db"] * float(rng.uniform(1.6, 2.5))
        return p

    def solve(self, item: Item) -> float:
        sub = item.params["subtype"]
        if sub == "path_att":
            v = canon_scalar(item, "gamma") * canon_scalar(item, "length") / 1000.0
        elif sub == "accum":
            v = float(np.sum(canon_col(item, "rate"))) * canon_scalar(item, "dt") / 60.0
        elif sub == "mean_rate":
            v = canon_scalar(item, "depth") / (canon_scalar(item, "dur") / 60.0)
        else:
            v = canon_scalar(item, "att") / (canon_scalar(item, "length") / 1000.0)
        return answer_from_canonical(item, v)

    def wrong_hint(self, item: Item, rng: np.random.Generator) -> tuple[str, float]:
        f = float(rng.choice([1000.0, 0.001, 60.0, 1.0 / 60.0]))
        return "precomputed_result", float(f"{float(item.answer.value) * f:.4g}")
