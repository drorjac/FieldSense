# Applied ML evaluation lab

Three self-contained projects in one repo, built on a shared core. Each project has its own README,
configs, tests, `make run` and results.

| Project | What it does | Role it targets |
|---|---|---|
| [`sensor_eval/`](sensor_eval) | Tests whether LLMs and tool-using LLM agents reason about physical sensor data or exploit shortcuts (seeded perturbations, leakage traps, sandboxed agent mode). | Microsoft AI Red Team; LLM/agent evaluation |
| [`agentic_ops/`](agentic_ops) | An agent operates a simulated 6-node network with tools (query telemetry, change config, open incident) to meet an SLA. It compares a scripted runbook, PPO and an LLM agent (local open model or text mocks) under misleading telemetry, prompt injection in tool outputs, and distribution shift. Reports success rate, cost and failure modes with CIs. | AWS Applied Scientist, Agentic AI; Microsoft AI Red Team |
| [`noisy_profiles/`](noisy_profiles) | Long-term user profiles from sparse, noisy event streams: popularity, BPR-MF, SASRec, text-embedding profiles and a hybrid, on synthetic streams with known ground truth and on MovieLens-1M. Leakage-checked time splits; Recall/NDCG, calibration and cold start; robustness to injected noise and fake users. | Amazon Applied Scientist, Personalization |

One-page results: [agentic_ops](agentic_ops/RESULTS.md), [noisy_profiles](noisy_profiles/RESULTS.md);
sensor_eval: headline at the top of its [README](sensor_eval/README.md), full [report](sensor_eval/results/report.md). All results
were run locally on a laptop CPU with open models and open data. No paid API was called.

## Shared core (`core/`, import name `labcore`)

The shared core holds code that more than one project uses:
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
python -m venv .venv && source .venv/bin/activate
make install      # core + every project, editable, with test extras
make test-all     # offline: no API key, no downloads
make run-all      # each project's offline smoke run
```

CI runs lint, type checks, tests and the smoke run for every project on Python 3.10 and 3.12.

## Licence

MIT (`LICENSE`). Third-party data keeps its own licence; see each project's README.
