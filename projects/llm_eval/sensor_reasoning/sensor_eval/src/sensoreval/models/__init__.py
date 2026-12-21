"""Model factory. A model spec is a dict from the YAML config, e.g.

    {provider: hf, id: Qwen/Qwen2.5-3B-Instruct, dtype: float16}
    {provider: mock, id: reference_solver}
    {provider: anthropic, id: claude-haiku-5-5, price_in: 1.0, price_out: 5.0}
"""

from __future__ import annotations

from typing import Any

from labcore.llm import build_llm

from .base import BudgetExceeded, BudgetTracker, CachedModel, Completion, Model
from .mock import MOCKS


def build_model(spec: dict[str, Any], budget: BudgetTracker) -> Model:
    provider = spec["provider"]
    if provider == "mock":
        return MOCKS[spec["id"]]()
    return build_llm(spec, budget)


def model_display_name(spec: dict[str, Any]) -> str:
    if spec.get("name"):
        return str(spec["name"])
    if spec["provider"] == "mock":
        return f"mock/{spec['id']}"
    if spec["provider"] == "hf":
        return f"hf/{spec['id'].split('/')[-1]}"
    return str(spec["id"])


__all__ = ["BudgetExceeded", "BudgetTracker", "CachedModel", "Completion", "Model", "build_model", "model_display_name"]
