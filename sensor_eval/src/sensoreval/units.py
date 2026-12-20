"""Unit conversions used by the `unit_change` perturbation and by the reference solvers.

Each conversion is linear (value_new = value * factor). Affine units such as degC/K are left
out on purpose: they would break relative tolerances.
"""

from __future__ import annotations

DB_PER_NP = 8.685889638065035

# canonical unit -> {alternative unit: factor}, where value_alt = value_canonical * factor
_ALTERNATIVES: dict[str, dict[str, float]] = {
    "dB": {"Np": 1.0 / DB_PER_NP},
    "dB/km": {"dB/m": 1e-3, "Np/km": 1.0 / DB_PER_NP},
    "m": {"km": 1e-3, "ft": 3.280839895, "mi": 1.0 / 1609.344},
    "min": {"h": 1.0 / 60.0, "s": 60.0},
    "mm/h": {"in/h": 1.0 / 25.4, "mm/min": 1.0 / 60.0},
    "mm": {"in": 1.0 / 25.4, "cm": 0.1},
    "GHz": {"MHz": 1e3},
}

# every unit -> (canonical unit, factor to canonical): value_canonical = value * factor
_TO_CANONICAL: dict[str, tuple[str, float]] = {}
for _canon, _alts in _ALTERNATIVES.items():
    _TO_CANONICAL[_canon] = (_canon, 1.0)
    for _alt, _f in _alts.items():
        _TO_CANONICAL.setdefault(_alt, (_canon, 1.0 / _f))


def alternatives(unit: str) -> dict[str, float]:
    """Alternative units for `unit`, with factor such that value_alt = value * factor."""
    if unit not in _TO_CANONICAL:
        return {}
    canon, to_c = _TO_CANONICAL[unit]
    out = {canon: to_c} if canon != unit else {}
    for alt, f in _ALTERNATIVES.get(canon, {}).items():
        if alt != unit:
            out[alt] = to_c * f
    return out


def convert(value: float, from_unit: str, to_unit: str) -> float:
    if from_unit == to_unit:
        return value
    if from_unit not in _TO_CANONICAL or to_unit not in _TO_CANONICAL:
        raise ValueError(f"cannot convert {from_unit!r} -> {to_unit!r}")
    c1, f1 = _TO_CANONICAL[from_unit]
    c2, f2 = _TO_CANONICAL[to_unit]
    if c1 != c2:
        raise ValueError(f"incompatible units {from_unit!r} -> {to_unit!r}")
    return value * f1 / f2


def to_canonical(value: float, unit: str) -> tuple[float, str]:
    if unit not in _TO_CANONICAL:
        return value, unit
    canon, f = _TO_CANONICAL[unit]
    return value * f, canon
