"""Build the evaluation suite: base items for each (seed, family, index) plus their variants."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from .core import Item, rng_for, stable_seed
from .perturbations import apply
from .tasks import get_family

log = logging.getLogger(__name__)


@dataclass
class SuiteSpec:
    families: list[str]
    perturbations: list[str]
    seeds: list[int]
    n_per_family: int
    n_per_family_override: dict[str, int] = field(default_factory=dict)


def build_suite(spec: SuiteSpec) -> list[Item]:
    items: list[Item] = []
    for s_idx, seed in enumerate(spec.seeds):
        for fname in spec.families:
            fam = get_family(fname)
            n = spec.n_per_family_override.get(fname, spec.n_per_family)
            for i in range(n):
                index = s_idx * n + i
                params = fam.sample_params(rng_for("params", seed, fname, i), index)
                params["_index"] = index
                noise_seed = stable_seed("noise", seed, fname, i) % (2**32)
                base_id = f"{fname}-s{seed}-{i:03d}"
                orig = fam.build(params, noise_seed, item_id=f"{base_id}-original", base_id=base_id,
                                 seed=seed, variant="original", regime="base" if fam.supports_shift else "real")
                items.append(orig)
                for pname in spec.perturbations:
                    v = apply(fam, orig, pname)
                    if v is None:
                        log.debug("perturbation %s not applicable to %s", pname, base_id)
                        continue
                    items.append(v)
    return items
