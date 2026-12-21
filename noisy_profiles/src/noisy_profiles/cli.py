"""Command line: data / eval / report. Paths are relative to the project folder."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from labcore.config import load_yaml
from labcore.logs import get_logger

log = get_logger("noisy_profiles")


def parse_corruption(text: str, seed: int) -> Any:
    from .corrupt import Corruption

    if text in ("none", "clean"):
        return Corruption()
    kind, rate = text.rsplit("_", 1)
    return Corruption(kind, float(rate), seed=seed)


def load_dataset(spec: dict[str, Any], raw_dir: str) -> Any:
    if spec["source"] == "synthetic":
        from .synth import SynthConfig, generate

        keys = SynthConfig.__dataclass_fields__
        return generate(SynthConfig(**{k: v for k, v in spec.items() if k in keys}))
    if spec["source"] == "movielens":
        from .movielens import load

        return load(raw_dir)
    raise ValueError(f"unknown source {spec['source']!r}")


def cmd_data(a: argparse.Namespace) -> None:
    from .movielens import download

    print(f"MovieLens-1M in {download(a.raw_dir)} (MD5 verified)")


def cmd_eval(a: argparse.Namespace) -> None:
    from .evaluate import run, split_for

    cfg = load_yaml(a.config, a.set)
    out = Path(cfg.get("output_dir", "results/runs")) / (a.name or cfg.get("name", Path(a.config).stem))
    tasks = [(spec, c) for spec in cfg["runs"] for c in spec.get("corruptions", ["none"])]
    tasks.sort(key=lambda t: t[1] not in ("none", "clean"))  # every clean run first, then robustness
    cache: dict[str, Any] = {}
    for spec, ctext in tasks:
        key = f"{spec['source']}_{spec.get('seed', 0)}"
        if key not in cache:
            cache.clear()  # keep one dataset in memory at a time
            cache[key] = load_dataset(spec, cfg.get("raw_dir", "data/raw"))
        ds = cache[key]
        corruption = parse_corruption(ctext, int(cfg.get("seed", 0)))
        if (out / "meta" / f"{ds.name}_{corruption.label}" / "run_meta.json").exists():
            log.info("%s %s already done, skipping", ds.name, corruption.label)
            continue
        log.info("running %s %s", ds.name, corruption.label)
        run(cfg, ds, out, corruption, split_for(ds, cfg))
    print(f"results in {out}")


def cmd_report(a: argparse.Namespace) -> None:
    from .report import build_report, records_file

    runs = [Path(r) for r in a.runs if records_file(Path(r), "users") is not None]
    if not runs:
        raise SystemExit("no users.jsonl in the given run folders")
    build_report(runs, Path(a.out), n_boot=a.n_boot)
    print(f"report written to {Path(a.out) / 'report.md'}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="noisy-profiles", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("data", help="download MovieLens-1M and verify its MD5")
    d.add_argument("--raw-dir", default="data/raw")
    d.set_defaults(fn=cmd_data)
    e = sub.add_parser("eval", help="fit and evaluate all models for every dataset x corruption in the config")
    e.add_argument("-c", "--config", required=True)
    e.add_argument("--set", action="append", default=[], help="override, e.g. --set sasrec.epochs=2")
    e.add_argument("--name")
    e.set_defaults(fn=cmd_eval)
    r = sub.add_parser("report")
    r.add_argument("runs", nargs="+")
    r.add_argument("-o", "--out", default="results")
    r.add_argument("--n-boot", type=int, default=2000)
    r.set_defaults(fn=cmd_report)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
