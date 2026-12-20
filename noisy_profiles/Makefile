PY ?= python
.PHONY: install run data eval report test lint

install:
	$(PY) -m pip install -e ../core -e ".[dev]"

run:  ## offline smoke: small synthetic data, all models, clean + noise + shilling, report (about 1 minute)
	noisy-profiles eval -c configs/ci.yaml
	noisy-profiles report results/runs/ci -o results/runs/ci/report --n-boot 300

data:  ## download MovieLens-1M into data/raw (gitignored) and verify the MD5 published by GroupLens
	noisy-profiles data

eval: data  ## the main experiment (about 1.5 h on a laptop CPU)
	noisy-profiles eval -c configs/main.yaml

report:
	noisy-profiles report results/runs/main -o results

test:
	$(PY) -m pytest -q

lint:
	ruff check . && mypy
