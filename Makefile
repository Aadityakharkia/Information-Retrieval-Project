.PHONY: install build serve test eval clean claim-search benchmark-install benchmark benchmark-collect benchmark-evaluate

PY ?= .venv/bin/python

install:        ## create venv and install dependencies
	python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

build:          ## (re)build chunks, inverted index and dense embeddings from data/raw
	rm -f data/processed/*.pkl data/processed/*.npy
	$(PY) -c "from backend.pipeline import get_pipeline; get_pipeline().initialize()"

serve:          ## UI + API on http://127.0.0.1:5000
	$(PY) -m backend.app

claim-search:   ## install/start official SearXNG on localhost:8080 (separate terminal)
	$(PY) scripts/start_claim_search.py

test:
	$(PY) -m pytest

eval:           ## retrieval benchmark -> eval/results/
	$(PY) -m eval.run_retrieval_eval

benchmark-install: ## official BEIR evaluation dependencies
	$(PY) -m pip install -r requirements-benchmark.txt

benchmark:      ## export, retrieve and evaluate all five modes using BEIR
	$(PY) -m eval.beir_benchmark

benchmark-collect: ## collect reproducible rankings without requiring BEIR metrics
	$(PY) -m eval.beir_benchmark --stage collect

benchmark-evaluate: ## evaluate saved runs with BEIR, without repeating retrieval
	$(PY) -m eval.beir_benchmark --stage evaluate

clean:
	find . -name __pycache__ -not -path "./.venv/*" -prune -exec rm -rf {} +
	rm -rf .pytest_cache
