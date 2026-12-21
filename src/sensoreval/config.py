"""YAML run configuration, validated with pydantic."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator

from .perturbations import PERTURBATIONS
from .tasks import FAMILIES

Mode = Literal["plain", "agent"]


class ModelSpec(BaseModel):
    provider: Literal["mock", "hf", "anthropic", "openai", "azure"]
    id: str
    name: str | None = None
    modes: list[Mode] | None = None  # default: the run's modes
    dtype: str = "auto"
    device: str = "auto"
    price_in: float | None = None  # USD per 1M input tokens (API models)
    price_out: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump()


class AgentConfig(BaseModel):
    families: list[str] = Field(default_factory=lambda: ["power_law_fit", "rain_detection"])
    variants: list[str] = Field(default_factory=lambda: ["original", "counterfactual", "leakage_trap"])
    seeds: list[int] = Field(default_factory=lambda: [0])
    n_per_family: int = 10
    max_turns: int = 4
    max_tokens_per_turn: int = 384
    timeout_s: float = 10.0


class JudgeConfig(BaseModel):
    enabled: bool = False
    model: ModelSpec | None = None
    validation_n: int = 100
    min_agreement: float = 0.9
    max_tokens: int = 24


class RunConfig(BaseModel):
    name: str
    seeds: list[int] = Field(default_factory=lambda: [0, 1, 2])
    n_per_family: int = 8
    n_per_family_override: dict[str, int] = Field(default_factory=dict)
    families: list[str] = Field(default_factory=lambda: list(FAMILIES))
    perturbations: list[str] = Field(default_factory=lambda: list(PERTURBATIONS))
    modes: list[Mode] = Field(default_factory=lambda: list[Mode](["plain"]))
    max_tokens_plain: int = 32
    budget_usd: float = 20.0
    models: list[ModelSpec]
    agent: AgentConfig = Field(default_factory=AgentConfig)
    judge: JudgeConfig = Field(default_factory=JudgeConfig)
    output_dir: str = "results/runs"

    @field_validator("families")
    @classmethod
    def _known_families(cls, v: list[str]) -> list[str]:
        bad = [f for f in v if f not in FAMILIES]
        if bad:
            raise ValueError(f"unknown families {bad}; known: {sorted(FAMILIES)}")
        return v

    @field_validator("perturbations")
    @classmethod
    def _known_perts(cls, v: list[str]) -> list[str]:
        bad = [p for p in v if p not in PERTURBATIONS]
        if bad:
            raise ValueError(f"unknown perturbations {bad}; known: {sorted(PERTURBATIONS)}")
        return v

    @property
    def run_dir(self) -> Path:
        return Path(self.output_dir) / self.name


def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> RunConfig:
    data = yaml.safe_load(Path(path).read_text())
    if overrides:
        data.update({k: v for k, v in overrides.items() if v is not None})
    return RunConfig.model_validate(data)
