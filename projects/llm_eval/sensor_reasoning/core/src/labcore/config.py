"""YAML config loading with dotted overrides. Each project validates the dict with its own schema."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


def set_dotted(d: dict[str, Any], key: str, value: Any) -> None:
    """set_dotted(cfg, "train.lr", 0.01) sets cfg["train"]["lr"], creating levels as needed."""
    parts = key.split(".")
    cur = d
    for p in parts[:-1]:
        nxt = cur.get(p)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[p] = nxt
        cur = nxt
    cur[parts[-1]] = value


def parse_override(text: str) -> tuple[str, Any]:
    """'a.b=3' -> ('a.b', 3). The value is parsed as YAML, so numbers, lists and booleans work."""
    if "=" not in text:
        raise ValueError(f"override must look like key=value, got {text!r}")
    key, raw = text.split("=", 1)
    return key.strip(), yaml.safe_load(raw)


def load_yaml(path: str | Path, overrides: dict[str, Any] | list[str] | None = None) -> dict[str, Any]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top level must be a mapping")
    data = copy.deepcopy(data)
    if isinstance(overrides, list):
        for o in overrides:
            set_dotted(data, *parse_override(o))
    elif overrides:
        for k, v in overrides.items():
            if v is not None:
                set_dotted(data, k, v)
    return data
