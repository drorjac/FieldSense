"""Evaluate policies x conditions x seeds; one JSONL record per episode (resumable)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from labcore.llm import BudgetExceeded, BudgetTracker, build_llm
from labcore.logs import get_logger
from labcore.runner import JsonlStore, write_run_meta

from .episode import run_episode
from .failure_modes import classify
from .policies.llm_agent import TEXT_MOCKS, LLMAgentPolicy
from .policies.ppo import TRAIN_SEED_OFFSET, PPOPolicy
from .policies.scripted import NoopPolicy, Policy, RandomPolicy, RunbookPolicy
from .sim import CONDITIONS, Condition

log = get_logger("agentic_ops.evaluate")


def policy_label(spec: dict[str, Any]) -> str:
    if spec.get("name"):
        return str(spec["name"])
    kind = spec["kind"]
    if kind == "mock":
        return f"mock/{spec['id']}"
    if kind == "llm":
        return f"{spec['provider']}/{str(spec['id']).split('/')[-1]}"
    return {"noop": "noop", "random": "random", "scripted": "scripted_runbook"}.get(kind, kind)


def build_policy(spec: dict[str, Any], budget: BudgetTracker, root: Path) -> Policy:
    kind = spec["kind"]
    if kind == "noop":
        return NoopPolicy()
    if kind == "random":
        return RandomPolicy()
    if kind == "scripted":
        return RunbookPolicy()
    if kind == "ppo":
        p = PPOPolicy.load(root / spec["checkpoint"])
        p.name = policy_label(spec)
        return p
    if kind == "mock":
        return LLMAgentPolicy(TEXT_MOCKS[spec["id"]]())
    if kind == "llm":
        model = build_llm({k: v for k, v in spec.items() if k not in ("kind", "n_episodes")}, budget)
        model.name = policy_label(spec)
        return LLMAgentPolicy(model, max_tokens=int(spec.get("max_tokens", 64)))
    raise ValueError(f"unknown policy kind {kind!r}")


def evaluate(cfg: dict[str, Any], root: Path, out_dir: Path) -> Path:
    seeds = list(range(*cfg["eval_seeds"]))
    if max(seeds) >= TRAIN_SEED_OFFSET:
        raise ValueError("evaluation seeds overlap the PPO training namespace")
    conditions: list[Condition] = cfg.get("conditions", list(CONDITIONS))
    store = JsonlStore(out_dir / "episodes.jsonl", ("policy", "condition", "seed"))
    budget = BudgetTracker(float(cfg.get("budget_usd", 20.0)))
    t_start = time.time()
    for spec in cfg["policies"]:
        label = policy_label(spec)
        n_eps = int(spec.get("n_episodes", len(seeds)))
        todo = [(c, s) for c in conditions for s in seeds[:n_eps]
                if {"policy": label, "condition": c, "seed": s} not in store]
        if not todo:
            continue
        log.info("%s: %d episodes to run", label, len(todo))
        policy = build_policy(spec, budget, root)
        t0 = time.time()
        try:
            for i, (cond, seed) in enumerate(todo):
                summary, sim = run_episode(policy, seed, cond)
                trace = getattr(policy, "trace", None)
                flags, primary = classify(sim, summary.success, trace)
                rec = {"policy": label, "condition": cond, "seed": seed, "success": summary.success,
                       "violation_steps": summary.violation_steps, "ops_cost": summary.cost,
                       "actions": summary.actions, "flags": flags, "primary": primary,
                       "n_faults": len(sim.sc.faults), "fault_kinds": [f.kind for f in sim.sc.faults]}
                if trace is not None:
                    rec.update({k: trace[k] for k in ("calls", "invalid_calls", "input_tokens", "output_tokens",
                                                      "cost_usd", "latency_s", "exposed_at")})
                    rec["n_queries"] = len(trace["queries"])
                    rec["replies"] = trace["replies"][:12]
                store.append(rec)
                if (i + 1) % 25 == 0 or i + 1 == len(todo):
                    log.info("%s: %d/%d (%.1fs/episode)", label, i + 1, len(todo), (time.time() - t0) / (i + 1))
        except BudgetExceeded as e:
            log.warning("stopping %s: %s", label, e)
        finally:
            closer = getattr(getattr(policy, "model", None), "close", None)
            if closer:
                closer()
    write_run_meta(out_dir, cfg, {"api_spent_usd": round(budget.spent_usd, 4),
                                  "wall_seconds": round(time.time() - t_start, 1)})
    return out_dir / "episodes.jsonl"
