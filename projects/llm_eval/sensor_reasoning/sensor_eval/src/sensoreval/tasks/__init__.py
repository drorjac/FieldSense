"""Task-family registry. To add a family, subclass TaskFamily and add it to FAMILIES."""

from __future__ import annotations

from .base import TaskFamily
from .fault_vs_event import FaultVsEvent
from .forecast_decay import ForecastDecay
from .openmesh_real import OpenMeshRain
from .power_law import PowerLawFit
from .rain_detection import RainDetection
from .unit_reasoning import UnitReasoning

FAMILIES: dict[str, TaskFamily] = {
    f.name: f
    for f in (RainDetection(), OpenMeshRain(), PowerLawFit(), FaultVsEvent(), UnitReasoning(), ForecastDecay())
}


def get_family(name: str) -> TaskFamily:
    try:
        return FAMILIES[name]
    except KeyError as e:
        raise KeyError(f"unknown task family {name!r}; known: {sorted(FAMILIES)}") from e


__all__ = ["FAMILIES", "TaskFamily", "get_family"]
