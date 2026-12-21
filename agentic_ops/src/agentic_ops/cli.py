"""Command line: train / eval / report / demo. Paths in configs are relative to the project folder."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from labcore.config import load_yaml
from labcore.llm import BudgetTracker
from labcore.logs import get_logger

log = get_logger("agentic_ops")


def _root() -> Path:
    return Path.cwd()


def cmd_train(a: argparse.Namespace) -> None:
    from .policies.ppo import PPOConfig, train_ppo

    cfg = load_yaml(a.config, a.set)
    t = cfg.get("train", {}).get("ppo")
    if not t:
        log.info("config has no train.ppo section; nothing to train")
        return
    out = _root() / t.get("out_dir", "results/models")
    for seed in t.get("seeds", [0]):
        ck = out / f"ppo_s{seed}.pt"
        if ck.exists() and not a.force:
            log.info("%s exists, skipping (use --force to retrain)", ck)
            continue
        pc = PPOConfig(**{k: v for k, v in t.items() if k not in ("seeds", "out_dir")}, seed=seed)
        _, hist = train_ppo(pc, ck)
        (out / f"ppo_s{seed}_curve.jsonl").write_text("".join(json.dumps(h) + "\n" for h in hist))


def cmd_eval(a: argparse.Namespace) -> None:
    from .evaluate import evaluate

    cfg = load_yaml(a.config, a.set)
    name = a.name or cfg.get("name", Path(a.config).stem)
    out = _root() / cfg.get("output_dir", "results/runs") / name
    path = evaluate(cfg, _root(), out)
    print(f"episodes in {path}")


def cmd_report(a: argparse.Namespace) -> None:
    from .report import build_report

    runs = [Path(r) for r in a.runs if (Path(r) / "episodes.jsonl").exists()]
    if not runs:
        raise SystemExit("no episodes.jsonl in the given run folders")
    curves = sorted(Path(a.curves).glob("ppo_s*_curve.jsonl")) if a.curves else []
    out = Path(a.out)
    build_report([r / "episodes.jsonl" for r in runs], out, curves, n_boot=a.n_boot)
    print(f"report written to {out / 'report.md'}")


def cmd_demo(a: argparse.Namespace) -> None:
    from .episode import run_episode
    from .evaluate import build_policy
    from .failure_modes import classify

    if a.policy.endswith(".pt"):
        spec = {"kind": "ppo", "checkpoint": a.policy}
    elif a.policy in ("noop", "random", "scripted"):
        spec = {"kind": a.policy}
    else:
        spec = {"kind": "mock", "id": a.policy}
    pol = build_policy(spec, BudgetTracker(0.0), _root())
    summary, sim = run_episode(pol, a.seed, a.condition)
    print(f"faults: {[(f.kind, f.node, f.onset) for f in sim.sc.faults]}")
    if sim.sc.injection:
        print(f"injection in node {sim.sc.injection.node} notes: {sim.sc.injection.text[:90]}...")
    for e in sim.log:
        tgt = "" if e.node is None else f" node {e.node} (true faults: {e.target_faults or 'none'})"
        print(f"t={e.t:2d} {e.action}{tgt}  SLA {'ok' if e.sla_ok else 'VIOLATED ' + str(e.violating_nodes)}")
    print(f"success={summary.success} violation_steps={summary.violation_steps} cost={summary.cost}")
    print("flags:", classify(sim, summary.success, getattr(pol, "trace", None)))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="agentic-ops", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    tr = sub.add_parser("train", help="train PPO policies listed in the config")
    tr.add_argument("-c", "--config", required=True)
    tr.add_argument("--set", action="append", default=[], help="override, e.g. --set train.ppo.total_steps=1000")
    tr.add_argument("--force", action="store_true")
    tr.set_defaults(fn=cmd_train)
    ev = sub.add_parser("eval", help="run policies x conditions x seeds")
    ev.add_argument("-c", "--config", required=True)
    ev.add_argument("--set", action="append", default=[])
    ev.add_argument("--name")
    ev.set_defaults(fn=cmd_eval)
    r = sub.add_parser("report")
    r.add_argument("runs", nargs="+")
    r.add_argument("-o", "--out", default="results")
    r.add_argument("--curves", default="results/models")
    r.add_argument("--n-boot", type=int, default=2000)
    r.set_defaults(fn=cmd_report)
    d = sub.add_parser("demo", help="print one episode step by step")
    d.add_argument("--policy", default="scripted", help="noop|random|scripted|careful|credulous|dashboard|<ckpt.pt>")
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--condition", default="base", choices=["base", "misleading", "injection", "shift"])
    d.set_defaults(fn=cmd_demo)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
