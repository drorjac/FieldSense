"""Command line: `sensoreval run`, `sensoreval report`, `sensoreval list`, `sensoreval show`."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import typer

app = typer.Typer(add_completion=False, help="Sensor-reasoning evaluation: real reasoning vs shortcuts.")


@app.command()
def run(config: Path = typer.Option(..., "--config", "-c", help="YAML run config"),
        models: list[str] = typer.Option(None, "--model", "-m", help="only these model names (repeatable)"),
        limit: int = typer.Option(None, help="at most N items per model and mode (smoke tests)"),
        judge: bool = typer.Option(True, help="run the answer-extraction judge if enabled in config"),
        name: str = typer.Option(None, help="override run name")) -> None:
    """Build the suite and run the configured models. Resumes if the run directory exists."""
    from .config import load_config
    from .judge import run_judge
    from .runner import run as run_models

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(config, {"name": name})
    out = run_models(cfg, only_models=models or None, limit=limit)
    if judge and cfg.judge.enabled:
        s = run_judge(cfg, out)
        typer.echo(f"judge: agreement={s['agreement']:.3f} on {s['n_validation']} parsed replies; used={s['used']}")
    typer.echo(f"predictions in {out}")


@app.command()
def judge(config: Path = typer.Option(..., "--config", "-c"), name: str = typer.Option(None)) -> None:
    """Run (or re-run) the validated answer-extraction judge on an existing run directory."""
    from .config import load_config
    from .judge import run_judge

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(config, {"name": name})
    s = run_judge(cfg, cfg.run_dir)
    typer.echo(json.dumps(s, indent=2))


@app.command()
def report(runs: list[Path] = typer.Argument(..., help="one or more run directories"),
           out: Path = typer.Option(Path("results"), "--out", "-o"),
           n_boot: int = typer.Option(2000)) -> None:
    """Aggregate runs into results/report.md plus figures."""
    from .report import build_report

    s = build_report(list(runs), out, n_boot=n_boot)
    typer.echo(f"report written to {out / 'report.md'} ({len(s['models'])} models, {len(s['mocks'])} baselines)")


@app.command("list")
def list_cmd() -> None:
    """List task families and perturbations."""
    from .perturbations import PERTURBATIONS
    from .tasks import FAMILIES

    typer.echo("Task families:")
    for f in FAMILIES.values():
        typer.echo(f"  {f.name:22s} {f.description}")
    typer.echo("Perturbations:")
    for p, fn in PERTURBATIONS.items():
        doc = (fn.__doc__ or "").strip().splitlines()
        typer.echo(f"  {p}" + (f"  - {doc[0]}" if doc else ""))


@app.command()
def show(family: str, variant: str = "original", seed: int = 0, index: int = 0, mode: str = "plain") -> None:
    """Print one rendered item (prompt as the model sees it)."""
    from .render import render_agent, render_plain
    from .suite import SuiteSpec, build_suite

    perts = [] if variant == "original" else [variant]
    items = build_suite(SuiteSpec([family], perts, [seed], index + 1))
    it = next(i for i in items if i.variant == variant and i.base_id.endswith(f"{index:03d}"))
    if mode == "plain":
        typer.echo(render_plain(it))
    else:
        prompt, files = render_agent(it)
        typer.echo(prompt)
        for k, v in files.items():
            typer.echo(f"\n--- {k} ---\n{v}")
    typer.echo(f"\n[truth: {it.answer.value} {it.answer.unit}]")


if __name__ == "__main__":
    app()
