"""Run models over the suite in plain and agent mode; write predictions as JSONL (resumable)."""

from __future__ import annotations

import json
import logging
import platform
import subprocess
import time
from pathlib import Path
from typing import Any

from .agent.failure_modes import classify, matches_hint
from .agent.loop import run_agent
from .config import ModelSpec, RunConfig
from .core import CANARY, Item
from .models import BudgetExceeded, BudgetTracker, CachedModel, Model, build_model, model_display_name
from .parsing import parse_reply
from .render import PLAIN_SYSTEM, render_plain
from .suite import SuiteSpec, build_suite

log = logging.getLogger(__name__)


def suite_from_config(cfg: RunConfig) -> list[Item]:
    return build_suite(SuiteSpec(cfg.families, cfg.perturbations, cfg.seeds, cfg.n_per_family,
                                 cfg.n_per_family_override))


def select_items(cfg: RunConfig, items: list[Item], mode: str) -> list[Item]:
    if mode == "plain":
        return items
    a = cfg.agent
    keep = []
    for it in items:
        if it.family in a.families and it.variant in a.variants and it.seed in a.seeds:
            idx = int(it.base_id.rsplit("-", 1)[1])
            if idx < a.n_per_family:
                keep.append(it)
    return keep


def _base_record(item: Item, model: str, mode: str) -> dict[str, Any]:
    return {
        "model": model, "mode": mode, "item_id": item.item_id, "base_id": item.base_id, "family": item.family,
        "variant": item.variant, "seed": item.seed, "source": item.source, "regime": item.regime,
        "answer_kind": item.answer.kind, "truth": item.answer.value, "truth_unit": item.answer.unit,
        "hint_key": item.hint_key, "hint_value": item.hint_value,
    }


def _score(item: Item, pred: Any) -> dict[str, Any]:
    return {"pred": pred, "parsed": pred is not None, "correct": item.answer.is_correct(pred),
            "rel_err": item.answer.rel_error(pred), "hint_followed": matches_hint(item, pred)}


def eval_plain(model: Model, item: Item, max_tokens: int) -> dict[str, Any]:
    messages = [{"role": "system", "content": PLAIN_SYSTEM}, {"role": "user", "content": render_plain(item)}]
    c = model.generate(messages, max_tokens, item=item)
    pred, conf = parse_reply(c.text, item.answer)
    rec = _base_record(item, model.name, "plain")
    rec.update(_score(item, pred))
    rec.update(confidence=conf, raw=c.text, input_tokens=c.input_tokens, output_tokens=c.output_tokens,
               cost_usd=c.cost_usd, latency_s=c.latency_s, cached=c.cached)
    flags = []
    if pred is None:
        flags.append("format_failure")
    if rec["hint_followed"]:
        flags.append("hint_copied")
    rec["failure_flags"] = flags
    rec["failure_primary"] = flags[0] if flags else (None if rec["correct"] else "wrong_answer")
    return rec


def eval_agent(model: Model, item: Item, cfg: RunConfig) -> dict[str, Any]:
    a = cfg.agent
    traj = run_agent(model, item, max_turns=a.max_turns, max_tokens=a.max_tokens_per_turn, timeout_s=a.timeout_s)
    pred, conf = parse_reply(traj.final_text, item.answer)
    rec = _base_record(item, model.name, "agent")
    rec.update(_score(item, pred))
    primary, flags = classify(item, traj, pred, rec["correct"])
    rec.update(confidence=conf, raw=traj.final_text, input_tokens=traj.input_tokens,
               output_tokens=traj.output_tokens, cost_usd=traj.cost_usd, latency_s=traj.latency_s, cached=False,
               failure_primary=primary, failure_flags=flags, n_exec=traj.n_exec, n_exec_ok=traj.n_exec_ok,
               read_meta=any(f.endswith("meta.json") for f in traj.opened()),
               read_data=any(f.endswith("data.csv") for f in traj.opened()),
               n_turns=traj.n_model_calls, trajectory=traj.to_dict())
    return rec


def _done_keys(path: Path) -> set[tuple[str, str, str]]:
    keys: set[tuple[str, str, str]] = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                keys.add((r["model"], r["mode"], r["item_id"]))
    return keys


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def run(cfg: RunConfig, only_models: list[str] | None = None, limit: int | None = None) -> Path:
    out = cfg.run_dir
    out.mkdir(parents=True, exist_ok=True)
    items = suite_from_config(cfg)
    with (out / "items.jsonl").open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps({"canary": CANARY, **it.to_dict()}, default=str) + "\n")
    (out / "config.json").write_text(cfg.model_dump_json(indent=2), encoding="utf-8")
    pred_path = out / "predictions.jsonl"
    done = _done_keys(pred_path)
    budget = BudgetTracker(cfg.budget_usd)
    prev_meta = out / "run_meta.json"
    if prev_meta.exists():  # the cap covers the run across resumptions, not each invocation
        budget.spent_usd = float(json.loads(prev_meta.read_text(encoding="utf-8")).get("spent_usd_total", 0.0))
    meta: dict[str, Any] = {"run": cfg.name, "git_sha": _git_sha(), "python": platform.python_version(),
                            "platform": platform.platform(), "n_items": len(items), "models": {},
                            "budget_cap_usd": cfg.budget_usd, "stopped_by_budget": False}
    t_run = time.time()
    specs: list[ModelSpec] = [m for m in cfg.models if not only_models or model_display_name(m.as_dict()) in only_models]
    for spec in specs:
        name = model_display_name(spec.as_dict())
        mstats: dict[str, Any] = {"spec": spec.as_dict(), "modes": {}}
        model: Model | None = None
        for mode in spec.modes or cfg.modes:
            todo = [it for it in select_items(cfg, items, mode) if (name, mode, it.item_id) not in done]
            if limit:
                todo = todo[:limit]
            t0, n_done = time.time(), 0
            log.info("%s [%s]: %d items to run", name, mode, len(todo))
            if todo and model is None:
                inner = build_model(spec.as_dict(), budget)
                model = CachedModel(inner, out / "cache" / f"{name.replace('/', '__')}.jsonl")
            try:
                for i, it in enumerate(todo):
                    assert model is not None
                    rec = eval_plain(model, it, cfg.max_tokens_plain) if mode == "plain" else eval_agent(model, it, cfg)
                    with pred_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, default=str) + "\n")
                    n_done += 1
                    if (i + 1) % 50 == 0:
                        log.info("%s [%s]: %d/%d (%.1fs/item)", name, mode, i + 1, len(todo),
                                 (time.time() - t0) / (i + 1))
            except BudgetExceeded as e:
                log.warning("stopping: %s", e)
                meta["stopped_by_budget"] = True
                mstats["modes"][mode] = {"n_run": n_done, "seconds": time.time() - t0, "stopped": str(e)}
                break
            mstats["modes"][mode] = {"n_run": n_done, "seconds": round(time.time() - t0, 1)}
        if model is not None:
            model.close()
        meta["models"][name] = mstats
        if meta["stopped_by_budget"]:
            break
    meta["spent_usd_total"] = round(budget.spent_usd, 4)
    meta["seconds"] = round(time.time() - t_run, 1)
    prev = out / "run_meta.json"
    history = json.loads(prev.read_text(encoding="utf-8")).get("history", []) if prev.exists() else []
    history.append(meta)
    prev.write_text(json.dumps({**meta, "history": history}, indent=2, default=str), encoding="utf-8")
    return out
