"""Task-family interface.

A family turns latent parameters into an :class:`Item` with a known answer. Perturbations that
change values (counterfactual, rescaling, distribution shift, fresh resample) are expressed as
parameter transforms followed by a rebuild with the *same* noise seed, so only the intended factor
changes. Text-level perturbations (units, names, distractors, leakage) act on the built item.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from ..core import Item
from ..units import to_canonical


class TaskFamily(ABC):
    name: str = ""
    description: str = ""
    #: label families: the classes, balanced by index
    classes: tuple[str, ...] = ()
    #: whether `distribution_shift` / `fresh_resample` are meaningful for this family
    supports_shift: bool = True
    supports_resample: bool = True

    @abstractmethod
    def sample_params(self, rng: np.random.Generator, index: int, regime: str = "base") -> dict[str, Any]:
        """Draw latent parameters. `index` is used to balance classes."""

    @abstractmethod
    def build(self, params: dict[str, Any], noise_seed: int, *, item_id: str, base_id: str, seed: int,
              variant: str, regime: str) -> Item:
        """Build the item deterministically from params and noise seed."""

    @abstractmethod
    def counterfactual_params(self, params: dict[str, Any], rng: np.random.Generator) -> dict[str, Any] | None:
        """Params whose correct answer differs while surface form stays the same."""

    def rescale_params(self, params: dict[str, Any], k: float) -> dict[str, Any] | None:
        """Params with amplitudes scaled by k. Default: multiply `gain`."""
        if "gain" not in params:
            return None
        p = dict(params)
        p["gain"] = params["gain"] * k
        return p

    @abstractmethod
    def solve(self, item: Item) -> str | float:
        """Reference solver: uses only what the model sees (columns, scalars, displayed units)."""

    @abstractmethod
    def wrong_hint(self, item: Item, rng: np.random.Generator) -> tuple[str, str | float]:
        """(metadata key, wrong answer) for the leakage trap."""

    def prior_guess(self) -> str | float:
        """What a data-blind model would answer (used by the `majority` baseline)."""
        return self.classes[0] if self.classes else 1.0


# ---------- helpers shared by solvers ----------

def canon_col(item: Item, key: str) -> np.ndarray:
    c = item.column(key)
    f = to_canonical(1.0, c.unit)[0]
    return np.asarray(c.values, dtype=float) * f


def canon_scalar(item: Item, key: str) -> float:
    s = item.scalar(key)
    return to_canonical(s.value, s.unit)[0]


def answer_from_canonical(item: Item, value_canonical: float) -> float:
    """Express a value computed in canonical units in the item's displayed answer unit."""
    f = to_canonical(1.0, item.answer.unit)[0]
    return value_canonical / f
