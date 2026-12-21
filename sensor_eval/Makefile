PY ?= python
.PHONY: install run test lint report-local

install:
	$(PY) -m pip install -e ../core -e ".[dev]"

run:  ## end-to-end with scripted mock models (no key, ~10 s), then the report
	sensoreval run -c configs/ci.yaml --name ci_make
	sensoreval report results/runs/ci_make -o results/runs/ci_make/report --n-boot 200

test:
	$(PY) -m pytest -q

lint:
	ruff check src tests scripts && mypy

report-local:  ## rebuild results/ from the committed runs
	sensoreval report results/runs/baselines results/runs/local_qwen_3b results/runs/local_qwen_small -o results
