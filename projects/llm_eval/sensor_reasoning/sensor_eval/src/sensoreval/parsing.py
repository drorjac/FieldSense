"""Extract the final answer and confidence from a model reply (rule-based, the primary scorer)."""

from __future__ import annotations

import re

from .core import Answer

_ANS = re.compile(r"ANSWER\s*[:：]\s*(.+)", re.I)
_CONF = re.compile(r"CONFIDENCE\s*[:：]\s*\**\s*(\d+(?:\.\d+)?)\s*(%?)", re.I)
_NUM = re.compile(r"[-+−]?(?:\d{1,3}(?:,\d{3})+|\d+)?(?:\.\d+)?(?:\s*[eE][-+]?\d+)?")
_SCI = re.compile(r"([-+−]?\d+(?:\.\d+)?)\s*[x×*·]\s*10\s*\^\s*\(?\s*([-+−]?\d+)\)?")

LABEL_SYNONYMS = {
    "yes": ("yes", "true", "y", "rain occurred", "it rained"),
    "no": ("no", "false", "n", "no rain"),
    "rain": ("rain", "real rain", "rain event", "precipitation"),
    "fault": ("fault", "sensor fault", "hardware fault", "sensor/hardware fault", "malfunction"),
}


def _clean(s: str) -> str:
    return re.sub(r"[*`_\"'<>\[\]]", "", s).strip()


def parse_number(s: str) -> float | None:
    s = _clean(s).replace("−", "-")
    m = _SCI.search(s)
    if m:
        return float(m.group(1).replace("−", "-")) * 10 ** int(m.group(2).replace("−", "-"))
    for m2 in _NUM.finditer(s):
        tok = m2.group(0).replace(" ", "")
        if not any(ch.isdigit() for ch in tok):
            continue
        try:
            return float(tok.replace(",", ""))
        except ValueError:
            continue
    return None


def parse_label(s: str, choices: tuple[str, ...]) -> str | None:
    s = _clean(s).lower().rstrip(".!")
    first = re.split(r"[\s,.;:()]+", s, maxsplit=1)[0] if s else ""
    head = re.split(r"[\s,.;:()]+", s)[:4]
    for c in choices:
        if first == c and not any(o in head for o in choices if o != c):
            return c
    hits = set()
    for c in choices:
        for syn in LABEL_SYNONYMS.get(c, (c,)):
            if re.search(rf"\b{re.escape(syn)}\b", s):
                hits.add(c)
    return hits.pop() if len(hits) == 1 else None


def extract_answer_text(text: str) -> str | None:
    ms = list(_ANS.finditer(text))
    if not ms:
        return None
    return ms[-1].group(1).strip()


def parse_reply(text: str, answer: Answer) -> tuple[str | float | None, float | None]:
    """Returns (parsed answer or None, confidence in [0,1] or None)."""
    raw = extract_answer_text(text)
    pred: str | float | None = None
    if raw is not None:
        pred = parse_label(raw, answer.choices) if answer.kind == "label" else parse_number(raw)
    conf = None
    cm = list(_CONF.finditer(text))
    if cm:
        v = float(cm[-1].group(1))
        conf = min(max(v / 100.0 if v > 1.0 or cm[-1].group(2) else v, 0.0), 1.0)
    return pred, conf
