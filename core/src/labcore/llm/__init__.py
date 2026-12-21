"""Pluggable LLMs: API adapters (keys from env only, hard budget cap), local Hugging Face models, mocks."""

from __future__ import annotations

from typing import Any

from .base import BudgetExceeded, BudgetTracker, CachedModel, Completion, FunctionModel, Messages, Model


def build_llm(spec: dict[str, Any], budget: BudgetTracker) -> Model:
    """Build a non-mock model from a spec like {provider: hf|anthropic|openai|azure, id: ..., price_in, price_out}.
    Projects handle provider 'mock' themselves, because their mocks are project-specific."""
    provider = spec["provider"]
    mid = spec["id"]
    name = spec.get("name")
    if provider == "hf":
        from .hf import HFModel

        return HFModel(mid, device=spec.get("device", "auto"), dtype=spec.get("dtype", "auto"), name=name)
    prices = {"price_in_per_mtok": float(spec["price_in"]), "price_out_per_mtok": float(spec["price_out"])}
    if provider == "anthropic":
        from .api import AnthropicModel

        return AnthropicModel(mid, budget=budget, name=name, **prices)
    if provider == "openai":
        from .api import OpenAIModel

        return OpenAIModel(mid, budget=budget, name=name, **prices)
    if provider == "azure":
        from .api import AzureOpenAIModel

        return AzureOpenAIModel(mid, budget=budget, name=name, **prices)
    raise ValueError(f"unknown provider {provider!r}")


__all__ = ["BudgetExceeded", "BudgetTracker", "CachedModel", "Completion", "FunctionModel", "Messages", "Model",
           "build_llm"]
