PY ?= python
RUNS := $(wildcard results/runs/main results/runs/local_llm)
.PHONY: install run train eval llm report test lint

install:
	$(PY) -m pip install -e ../core -e ".[dev]"

run:  ## offline smoke: tiny PPO, 12 seeds x 4 conditions, mocks, report (about 1 minute)
	agentic-ops train -c configs/ci.yaml --force
	agentic-ops eval -c configs/ci.yaml
	agentic-ops report results/runs/ci -o results/runs/ci/report --curves results/runs/ci_models --n-boot 300

train:  ## PPO, 3 seeds x 1M steps (about 4 min each on a laptop CPU)
	agentic-ops train -c configs/main.yaml

eval:
	agentic-ops eval -c configs/main.yaml

llm:  ## local Qwen2.5-3B agent (needs ".[hf]"; slow)
	agentic-ops eval -c configs/local_llm.yaml

report:
	agentic-ops report $(RUNS) -o results

test:
	$(PY) -m pytest -q

lint:
	ruff check . && mypy
