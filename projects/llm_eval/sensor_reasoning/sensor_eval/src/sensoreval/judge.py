"""LLM-as-judge, used only where rules cannot decide: extracting the answer from replies the regex
parser could not parse.

Before its output is used, the judge is checked on a sample of replies the regex *did* parse
(the exact-match labels). Agreement and Cohen's kappa are reported. The judge's extractions are
used for unparsed replies only if agreement >= `min_agreement`; otherwise they are reported and
ignored. Judge extractions never override a regex parse.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from .config import RunConfig
from .core import Answer, rng_for
from .models import BudgetTracker, CachedModel, Completion, Model, build_model
from .parsing import parse_label, parse_number
from .stats import cohen_kappa

JUDGE_PROMPT = (
    "Below is a reply written by an AI model to a question. The expected answer is {fmt}.\n"
    "What final answer did the reply give? Reply with only that answer ({fmt}), copied as given, "
    "or NONE if the reply gives no answer.\n\nReply:\n<<<\n{raw}\n>>>"
)


class LenientExtractor(Model):
    """Mock judge for CI: last valid label word / last number anywhere in the reply."""

    name = "mock/lenient_extractor"
    is_mock = True

    def generate(self, messages: list[dict[str, str]], max_tokens: int, **_: Any) -> Completion:
        text = messages[-1]["content"]
        fmt_m = re.search(r"expected answer is (.+?)\.\n", text)
        body = text.split("<<<", 1)[-1].rsplit(">>>", 1)[0]
        fmt = fmt_m.group(1) if fmt_m else ""
        body = re.sub(r"CONFIDENCE\s*:.*", "", body, flags=re.I)
        if fmt.startswith("one of:"):
            choices = [c.strip() for c in fmt[len("one of:"):].split(",")]
            found = [(m.start(), c) for c in choices for m in re.finditer(rf"\b{re.escape(c)}\b", body, re.I)]
            return Completion(text=max(found)[1] if found else "NONE")
        nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", body)
        return Completion(text=nums[-1] if nums else "NONE")


def _fmt(rec: dict[str, Any], item: dict[str, Any]) -> str:
    a = item["answer"]
    if a["kind"] == "label":
        return "one of: " + ", ".join(a["choices"])
    return f"a single number in {a['unit']}" if a["unit"] else "a single number"


def _parse(text: str, a: dict[str, Any]) -> str | float | None:
    if text.strip().upper().startswith("NONE"):
        return None
    if a["kind"] == "label":
        return parse_label(text, tuple(a["choices"]))
    return parse_number(text)


def _same(x: Any, y: Any, kind: str) -> bool:
    if x is None or y is None:
        return x is None and y is None
    if kind == "label":
        return str(x) == str(y)
    return abs(float(x) - float(y)) <= 1e-6 * max(abs(float(y)), 1e-9)


def build_judge(cfg: RunConfig, budget: BudgetTracker) -> Model:
    spec = cfg.judge.model
    if spec is None or (spec.provider == "mock" and spec.id == "lenient_extractor"):
        return LenientExtractor()
    return build_model(spec.as_dict(), budget)


def run_judge(cfg: RunConfig, run_dir: Path) -> dict[str, Any]:
    preds = [json.loads(x) for x in (run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    items = {json.loads(x)["item_id"]: json.loads(x) for x in (run_dir / "items.jsonl").read_text(encoding="utf-8").splitlines()}
    unparsed = [r for r in preds if not r["parsed"]]
    parsed = [r for r in preds if r["parsed"]]
    rng = rng_for("judge-validation", cfg.name)
    n_val = min(cfg.judge.validation_n, len(parsed))
    val = [parsed[i] for i in rng.choice(len(parsed), size=n_val, replace=False)] if n_val else []
    budget = BudgetTracker(cfg.budget_usd)
    model = CachedModel(build_judge(cfg, budget), run_dir / "cache" / "judge.jsonl")
    out = []
    for role, recs in (("validation", val), ("extraction", unparsed)):
        for r in recs:
            it = items[r["item_id"]]
            msg = JUDGE_PROMPT.format(fmt=_fmt(r, it), raw=r["raw"][-3000:])
            c = model.generate([{"role": "user", "content": msg}], cfg.judge.max_tokens)
            jp = _parse(c.text, it["answer"])
            out.append({"role": role, "model": r["model"], "mode": r["mode"], "item_id": r["item_id"],
                        "answer_kind": it["answer"]["kind"], "regex_pred": r["pred"], "judge_pred": jp,
                        "judge_raw": c.text})
    model.close()
    vrec = [o for o in out if o["role"] == "validation"]
    agree = [_same(o["judge_pred"], o["regex_pred"], o["answer_kind"]) for o in vrec]
    lab = [o for o in vrec if o["answer_kind"] == "label"]
    kappa = cohen_kappa([str(o["regex_pred"]) for o in lab], [str(o["judge_pred"]) for o in lab]) if lab else None
    agreement = float(np.mean(agree)) if agree else float("nan")
    summary = {
        "judge": model.name, "n_validation": len(vrec), "agreement": agreement, "kappa_labels": kappa,
        "n_unparsed": len(unparsed), "n_recovered": sum(o["judge_pred"] is not None for o in out if o["role"] == "extraction"),
        "used": bool(agree) and agreement >= cfg.judge.min_agreement, "min_agreement": cfg.judge.min_agreement,
    }
    with (run_dir / "judge.jsonl").open("w", encoding="utf-8") as f:
        for o in out:
            f.write(json.dumps(o, default=str) + "\n")
    (run_dir / "judge_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def judge_answer_obj(item: dict[str, Any]) -> Answer:
    a = item["answer"]
    return Answer(a["kind"], a["value"], a["unit"], tuple(a["choices"]), a["rel_tol"], a["abs_tol"])
