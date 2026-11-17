# Python 3.11+ is required. If `python3` is older: make install PYTHON=python3.12
PYTHON ?= python3
VENV := .venv
PY := $(VENV)/bin/python

.PHONY: install test demo stack stack-demo down

install:
	$(PYTHON) -m venv $(VENV)
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -e ".[dev]"

test:
	$(PY) -m pytest

demo:
	PYTHON=$(PY) bash scripts/run_demo.sh

stack:
	docker compose up -d --build

stack-demo:
	$(PY) scripts/stack_demo.py

down:
	docker compose down
