PY ?= python
PROJECTS := sensor_eval agentic_ops noisy_profiles
.PHONY: install test-all lint-all run-all

install:
	$(PY) -m pip install -e "core[dev]"
	for p in $(PROJECTS); do $(PY) -m pip install -e "$$p[dev]" || exit 1; done

test-all:
	cd core && $(PY) -m pytest -q
	for p in $(PROJECTS); do (cd $$p && $(PY) -m pytest -q) || exit 1; done

lint-all:
	cd core && ruff check . && mypy
	for p in $(PROJECTS); do (cd $$p && ruff check . && mypy) || exit 1; done

run-all:  ## offline smoke runs of every project
	for p in $(PROJECTS); do $(MAKE) -C $$p run || exit 1; done
