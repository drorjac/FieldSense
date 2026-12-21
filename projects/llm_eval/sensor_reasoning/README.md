# sensor_reasoning: do LLMs reason about sensor data, or take shortcuts?

The evaluation lives in [`sensor_eval/`](sensor_eval) (README, configs, tests, `make run`, results). It
uses a small shared package in `core/` (import name `labcore`).

| Project | What it does | Role it targets |
|---|---|---|
| [`sensor_eval/`](sensor_eval) | Tests whether LLMs and tool-using LLM agents reason about physical sensor data or exploit shortcuts (seeded perturbations, leakage traps, sandboxed agent mode). | Microsoft AI Red Team; LLM/agent evaluation |

Results: headline at the top of the [sensor_eval README](sensor_eval/README.md), full
[report](sensor_eval/results/report.md). All results were run locally on a laptop CPU with open models
and open data. No paid API was called.

Two sister projects from the same build, on the same shared core, live in
[edge-agent-lab, project 04](https://github.com/drorjac/edge-agent-lab/tree/main/projects/04-applied-ml-eval): tool-using agents under prompt injection and misleading
telemetry (`agentic_ops`), and user profiles from noisy event streams (`noisy_profiles`).

## Shared core (`core/`, import name `labcore`)

The shared core holds the reusable parts (the same package is used by the sister projects):
- seeding;
- YAML config with overrides;
- logging;
- leakage-checked time splits;
- ranking and calibration metrics;
- bootstrap CIs and paired tests (exact McNemar, sign-flip permutation, Holm);
- the figure style;
- resumable JSONL run records;
- LLM adapters with a hard budget cap (keys from environment variables only).

## Quick start

```bash
cd projects/llm_eval/sensor_reasoning
python -m venv .venv && source .venv/bin/activate
make install      # core + sensor_eval, editable, with test extras
make test-all     # offline: no API key, no downloads
make run-all      # offline smoke run
```

CI (`.github/workflows/sensor-reasoning.yml` at the repository root) runs lint, type checks, tests and
the smoke run for `core` and `sensor_eval` on Python 3.10 and 3.12.

## Licence

MIT (the repository's `LICENSE`). Third-party data keeps its own licence; see each project's README.
