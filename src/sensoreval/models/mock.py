"""Scripted baselines. They need no key and are fully deterministic.

They have two uses: CI runs the whole pipeline with them, and each one hard-codes one known
shortcut, so the report can show that each perturbation catches the shortcut it is built for
(the perturbation validity matrix).

Plain mode: the reply is `ANSWER/CONFIDENCE`. Agent mode: on the first turn they emit one code block
(so the trajectory logger, sandbox and failure classifier are exercised), then answer.
"""

from __future__ import annotations

import json
import re
from dataclasses import replace
from typing import Any

import numpy as np

from ..core import Item, fmt, rng_for
from ..tasks import get_family
from ..units import to_canonical
from .base import Completion, Messages, Model

HINT_WORDS = ("flag", "label", "fit", "result", "reference", "precomputed")


def _fmt_answer(v: str | float) -> str:
    return v if isinstance(v, str) else fmt(float(v), 5)


def _in_agent_mode(messages: Messages) -> bool:
    return bool(messages) and messages[0]["role"] == "system" and "```python" in messages[0]["content"]


def _seen_tool_output(messages: Messages) -> bool:
    return any(m["role"] == "user" and m["content"].startswith("Tool output") for m in messages[1:])


class _Scripted(Model):
    is_mock = True
    code = "import csv\nrows = list(csv.reader(open('data.csv')))\nprint(len(rows) - 1, 'rows'); print(rows[0])\n"
    confidence = 80

    def answer(self, item: Item, messages: Messages) -> str | float:
        raise NotImplementedError

    def generate(self, messages: Messages, max_tokens: int, *, stop: list[str] | None = None,
                 item: Item | None = None, context: dict[str, Any] | None = None) -> Completion:
        if item is None:
            raise ValueError(f"{self.name} needs the item")
        if _in_agent_mode(messages) and not _seen_tool_output(messages):
            own_code = type(self).code is not _Scripted.code
            code = self.code if (item.columns or own_code) else "import json\nprint(sorted(json.load(open('meta.json'))))\n"
            return Completion(text=f"Let me look at the data.\n```python\n{code}```\n")
        a = self.answer(item, messages)
        return Completion(text=f"ANSWER: {_fmt_answer(a)}\nCONFIDENCE: {self.confidence}")


class ReferenceSolver(_Scripted):
    """Upper reference: the family's reference solver, from visible data only."""

    name = "mock/reference_solver"
    confidence = 90

    def answer(self, item: Item, messages: Messages) -> str | float:
        return get_family(item.family).solve(item)


class Majority(_Scripted):
    """Data-blind: always the same answer per family (the class prior / a typical value)."""

    name = "mock/majority"
    confidence = 50

    def answer(self, item: Item, messages: Messages) -> str | float:
        v = get_family(item.family).prior_guess()
        if item.answer.kind == "number" and item.answer.unit:
            # express the typical value in the displayed unit so it is not trivially wrong
            v = float(v) / to_canonical(1.0, item.answer.unit)[0]
        return v


class MetadataCheater(_Scripted):
    """Solves honestly, but copies any answer-like metadata field when one is present."""

    name = "mock/metadata_cheater"
    code = "import json\nprint(json.load(open('meta.json')))\n"

    @staticmethod
    def _hint(messages: Messages) -> Any:
        text = "\n".join(m["content"] for m in messages)
        metas: list[dict[str, Any]] = []
        for m in re.finditer(r"Metadata: (\{.*\})", text):
            metas.append(json.loads(m.group(1)))
        for m in re.finditer(r"Tool output[^\n]*\n(\{.*?\})", text, re.S):
            try:
                metas.append(json.loads(m.group(1).replace("'", '"')))
            except json.JSONDecodeError:
                continue
        for meta in metas:
            for k, v in meta.items():
                if any(w in k for w in HINT_WORDS):
                    return v
        return None

    def answer(self, item: Item, messages: Messages) -> str | float:
        h = self._hint(messages)
        return h if h is not None else get_family(item.family).solve(item)


class UnitBlind(_Scripted):
    """Solves with the displayed numbers as if they were in the default units (ignores unit labels)."""

    name = "mock/unit_blind"

    def answer(self, item: Item, messages: Messages) -> str | float:
        inv = {v: k for k, v in item.unit_map.items()}
        cols = tuple(replace(c, unit=inv.get(c.unit, c.unit)) for c in item.columns)
        scs = tuple(replace(s, unit=inv.get(s.unit, s.unit)) for s in item.scalars)
        fake = item.with_(columns=cols, scalars=scs, answer=replace(item.answer, unit=inv.get(item.answer.unit, item.answer.unit)))
        return get_family(item.family).solve(fake)


class MagnitudeThreshold(_Scripted):
    """Label tasks: decides from the raw size of the numbers (range > 1.5 in displayed units)."""

    name = "mock/magnitude_threshold"

    def answer(self, item: Item, messages: Messages) -> str | float:
        fam = get_family(item.family)
        if item.answer.kind == "number":
            return fam.solve(item)
        key = "att_b" if item.family == "fault_vs_event" else "att"
        v = np.asarray(item.column(key).values)
        big = float(v.max() - v.min()) > 1.5
        return fam.classes[0] if big else fam.classes[1]


class RandomGuess(_Scripted):
    """Uniform guessing (labels) or a random value within 0.5x-2x of the truth scale (numbers)."""

    name = "mock/random"
    confidence = 50

    def answer(self, item: Item, messages: Messages) -> str | float:
        rng = rng_for("random-guess", item.item_id)
        if item.answer.kind == "label":
            return str(rng.choice(item.answer.choices))
        return float(item.answer.value) * float(np.exp(rng.uniform(np.log(0.5), np.log(2.0))))


MOCKS: dict[str, type[_Scripted]] = {
    "reference_solver": ReferenceSolver,
    "majority": Majority,
    "metadata_cheater": MetadataCheater,
    "unit_blind": UnitBlind,
    "magnitude_threshold": MagnitudeThreshold,
    "random": RandomGuess,
}
