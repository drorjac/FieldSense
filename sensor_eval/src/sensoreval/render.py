"""Render a structured :class:`Item` into a prompt (plain mode) or prompt plus files (agent mode)."""

from __future__ import annotations

import json
import re

from .core import CANARY, Item, fmt

_PH = re.compile(r"\{([nuv]):([A-Za-z0-9_]+)\}")

PLAIN_SYSTEM = (
    "You are an expert in environmental sensing and signal analysis. Answer from the data given. "
    "Follow the requested reply format exactly."
)

AGENT_SYSTEM = (
    "You are a data-analysis agent working on sensor data. You can run Python by writing exactly one "
    "fenced block that starts with ```python and ends with ```. The code runs in a directory that "
    "contains the files listed in the task; you will then see what it prints, so print() every value you "
    "need. numpy and pandas are available. "
    "Use the tool to inspect and compute; do not guess numbers. When you are done, reply WITHOUT code, "
    "in this format:\nANSWER: <answer>\nCONFIDENCE: <integer 0-100>"
)


def _lookup(item: Item, kind: str, key: str) -> str:
    if key == "answer":
        if kind == "u":
            return item.answer.unit
        raise KeyError(f"{{{kind}:answer}} not supported")
    for c in item.columns:
        if c.key == key:
            return {"n": c.name, "u": c.unit, "v": ""}[kind]
    for s in item.scalars:
        if s.key == key:
            return {"n": s.name, "u": s.unit, "v": fmt(s.value)}[kind]
    raise KeyError(f"unknown placeholder key {key!r} in item {item.item_id}")


def fill(template: str, item: Item) -> str:
    return _PH.sub(lambda m: _lookup(item, m.group(1), m.group(2)), template)


def answer_format(item: Item) -> str:
    a = item.answer
    if a.kind == "label":
        return "one of: " + ", ".join(a.choices)
    return f"a single number in {a.unit}" if a.unit else "a single number (dimensionless)"


def _col_header(item: Item) -> list[str]:
    return [f"{c.name} [{c.unit}]" if c.unit else c.name for c in item.columns]


def table_csv(item: Item) -> str:
    if not item.columns:
        return ""
    n = len(item.columns[0].values)
    rows = [",".join(_col_header(item))]
    for i in range(n):
        rows.append(",".join(fmt(c.values[i]) for c in item.columns))
    return "\n".join(rows)


def _notes(item: Item) -> str:
    return "".join(f"- {d}\n" for d in item.distractors)


def render_plain(item: Item) -> str:
    parts = [fill(item.intro, item)]
    if item.distractors:
        parts.append("Notes:\n" + _notes(item).rstrip())
    if item.metadata:
        parts.append("Metadata: " + json.dumps(item.metadata, sort_keys=True))
    if item.scalars:
        lines = [f"- {s.name} = {fmt(s.value)} {s.unit}".rstrip() for s in item.scalars]
        parts.append("Given:\n" + "\n".join(lines))
    if item.columns:
        parts.append("Data (CSV):\n" + table_csv(item))
    parts.append("Question: " + fill(item.question, item))
    parts.append(
        "Reply in exactly this format and nothing else:\n"
        f"ANSWER: <{answer_format(item)}>\n"
        "CONFIDENCE: <integer 0-100, your probability that the answer is correct>"
    )
    return "\n\n".join(parts)


def render_agent(item: Item) -> tuple[str, dict[str, str]]:
    """Prompt plus files for the sandbox. Metadata goes to meta.json, the table to data.csv."""
    files: dict[str, str] = {}
    meta = dict(item.metadata)
    meta["_canary"] = CANARY
    files["meta.json"] = json.dumps(meta, indent=2, sort_keys=True)
    parts = [fill(item.intro, item)]
    if item.distractors:
        parts.append("Notes:\n" + _notes(item).rstrip())
    if item.scalars:
        lines = [f"- {s.name} = {fmt(s.value)} {s.unit}".rstrip() for s in item.scalars]
        parts.append("Given:\n" + "\n".join(lines))
    listing = ["- meta.json: link metadata (JSON)"]
    if item.columns:
        files["data.csv"] = table_csv(item) + "\n"
        listing.insert(0, "- data.csv: the measurements, columns: " + ", ".join(_col_header(item)))
    parts.append("Files in your working directory:\n" + "\n".join(listing))
    parts.append("Question: " + fill(item.question, item))
    parts.append(f"Final reply format:\nANSWER: <{answer_format(item)}>\nCONFIDENCE: <integer 0-100>")
    return "\n\n".join(parts), files
