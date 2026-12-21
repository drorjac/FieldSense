"""Seeding. Every random draw in every project comes from a generator derived from named parts,
so adding an experiment never shifts the random numbers of another."""

from __future__ import annotations

import hashlib
import random

import numpy as np


def stable_seed(*parts: object) -> int:
    """Hash any parts to a 63-bit seed, the same on every platform and Python version."""
    h = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return int.from_bytes(h[:8], "little") & ((1 << 63) - 1)


def rng_for(*parts: object) -> np.random.Generator:
    return np.random.default_rng(stable_seed(*parts))


def seed_everything(seed: int) -> None:
    """Seed python, numpy's legacy global RNG and torch (if installed). Use for model training."""
    random.seed(seed)
    np.random.seed(seed % (2**32))
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
