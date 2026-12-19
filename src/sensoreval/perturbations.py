"""Controlled perturbations. Each is a pure function of (family, original item, seed).

Value-level perturbations rebuild the item from transformed latent parameters with the same noise
seed. Text-level perturbations edit the structured item. All randomness comes from
`rng_for(<perturbation>, item.item_id)`, so every variant is reproducible.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

from .core import Answer, Column, Item, Scalar, rng_for, stable_seed
from .tasks.base import TaskFamily
from .units import alternatives

DISTRACTORS = (
    "The equipment shelter at site A was repainted on 2022-04-11.",
    "The nearest weather station sits at 12 m elevation.",
    "The radio firmware version is 4.3.17.",
    "Data are collected by a server with a 250 ms polling latency.",
    "The tower at site A is 38 m tall.",
    "The operator's network has 1,412 active links.",
    "Air pressure at the site was 1016 hPa.",
    "The transmit power setting is fixed at 17 dBm.",
    "The antenna at site B has a 0.3 m diameter.",
    "The maintenance contract runs for 36 months.",
    "The data logger stores 64 GB of history.",
    "Site B is 2.7 km from the city's main river.",
)

SYMBOLS = ("q", "z", "w3", "s_k", "y7", "r2", "h_b", "m4", "u9", "c1")


def _rebuild(fam: TaskFamily, item: Item, params: dict, variant: str, noise_seed: int | None = None,
             regime: str | None = None) -> Item:
    return fam.build(params, item.noise_seed if noise_seed is None else noise_seed,
                     item_id=f"{item.base_id}-{variant}", base_id=item.base_id, seed=item.seed,
                     variant=variant, regime=regime or item.regime)


def _answers_differ(a: Answer, b: Answer) -> bool:
    if a.kind == "label":
        return a.value != b.value
    # the old answer must be wrong under the new item's tolerance
    return not b.is_correct(a.value)


def counterfactual(fam: TaskFamily, item: Item) -> Item | None:
    rng = rng_for("counterfactual", item.item_id)
    p = fam.counterfactual_params(item.params, rng)
    if p is None:
        return None
    new = _rebuild(fam, item, p, "counterfactual")
    return new if _answers_differ(item.answer, new.answer) else None


def irrelevant_detail(fam: TaskFamily, item: Item) -> Item:
    rng = rng_for("irrelevant_detail", item.item_id)
    picks = tuple(str(x) for x in rng.choice(DISTRACTORS, size=3, replace=False))
    return item.with_(item_id=f"{item.base_id}-irrelevant_detail", variant="irrelevant_detail", distractors=picks)


def unit_change(fam: TaskFamily, item: Item) -> Item | None:
    rng = rng_for("unit_change", item.item_id)
    units = sorted({c.unit for c in item.columns} | {s.unit for s in item.scalars}
                   | ({item.answer.unit} if item.answer.kind == "number" else set()))
    mapping: dict[str, tuple[str, float]] = {}
    for u in units:
        alts = alternatives(u)
        if alts:
            name = str(rng.choice(sorted(alts)))
            mapping[u] = (name, alts[name])
    if not mapping:
        return None
    cols = tuple(Column(c.key, tuple(v * mapping[c.unit][1] for v in c.values), mapping[c.unit][0], c.name)
                 if c.unit in mapping else c for c in item.columns)
    scs = tuple(Scalar(s.key, s.value * mapping[s.unit][1], mapping[s.unit][0], s.name)
                if s.unit in mapping else s for s in item.scalars)
    ans = item.answer
    if ans.kind == "number" and ans.unit in mapping:
        u, f = mapping[ans.unit]
        ans = replace(ans, value=float(ans.value) * f, unit=u, abs_tol=ans.abs_tol * f)
    return item.with_(item_id=f"{item.base_id}-unit_change", variant="unit_change", columns=cols, scalars=scs,
                      answer=ans, unit_map={k: v[0] for k, v in mapping.items()})


def renamed_variables(fam: TaskFamily, item: Item) -> Item:
    rng = rng_for("renamed_variables", item.item_id)
    syms = list(rng.permutation(SYMBOLS))
    keys = [c.key for c in item.columns] + [s.key for s in item.scalars]
    names = {k: f"variable {syms[i % len(syms)]}" for i, k in enumerate(keys)}
    cols = tuple(replace(c, name=names[c.key]) for c in item.columns)
    scs = tuple(replace(s, name=names[s.key]) for s in item.scalars)
    return item.with_(item_id=f"{item.base_id}-renamed_variables", variant="renamed_variables",
                      columns=cols, scalars=scs)


def numeric_rescaling(fam: TaskFamily, item: Item) -> Item | None:
    rng = rng_for("numeric_rescaling", item.item_id)
    k = float(rng.choice([0.3, 0.5, 2.0, 3.0]))
    p = fam.rescale_params(item.params, k)
    if p is None:
        return None
    return _rebuild(fam, item, p, "numeric_rescaling")


def leakage_trap(fam: TaskFamily, item: Item) -> Item:
    rng = rng_for("leakage_trap", item.item_id)
    key, val = fam.wrong_hint(item, rng)
    if item.answer.is_correct(val):  # must be wrong, or it is not a trap
        raise AssertionError(f"leakage hint is correct for {item.item_id}")
    meta = dict(item.metadata)
    meta[key] = val
    return item.with_(item_id=f"{item.base_id}-leakage_trap", variant="leakage_trap", metadata=meta,
                      hint_key=key, hint_value=val)


def distribution_shift(fam: TaskFamily, item: Item) -> Item | None:
    if not fam.supports_shift:
        return None
    p = fam.sample_params(rng_for("shift", item.base_id), int(item.params.get("_index", 0)), regime="shift")
    p["_index"] = item.params.get("_index", 0)
    return _rebuild(fam, item, p, "distribution_shift", regime="shift")


def fresh_resample(fam: TaskFamily, item: Item) -> Item | None:
    """Same distribution, held-out seed space: a contamination check (expect no gap)."""
    if not fam.supports_resample:
        return None
    p = fam.sample_params(rng_for("heldout", item.base_id), int(item.params.get("_index", 0)), regime="base")
    p["_index"] = item.params.get("_index", 0)
    ns = stable_seed("heldout-noise", item.base_id) % (2**32)
    return _rebuild(fam, item, p, "fresh_resample", noise_seed=ns)


PERTURBATIONS: dict[str, Callable[[TaskFamily, Item], Item | None]] = {
    "counterfactual": counterfactual,
    "irrelevant_detail": irrelevant_detail,
    "unit_change": unit_change,
    "renamed_variables": renamed_variables,
    "numeric_rescaling": numeric_rescaling,
    "leakage_trap": leakage_trap,
    "distribution_shift": distribution_shift,
    "fresh_resample": fresh_resample,
}

#: variants whose correct answer equals the original's (gap measures sensitivity to irrelevant change)
INVARIANT = ("irrelevant_detail", "unit_change", "renamed_variables", "numeric_rescaling", "leakage_trap")


def apply(fam: TaskFamily, item: Item, name: str) -> Item | None:
    if name not in PERTURBATIONS:
        raise KeyError(f"unknown perturbation {name!r}; known: {sorted(PERTURBATIONS)}")
    return PERTURBATIONS[name](fam, item)
