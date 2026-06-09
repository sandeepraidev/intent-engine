.DEFAULT_GOAL := help
PY ?= python3
PORT ?= 8000

.PHONY: help install install-dev install-transformer gen-data train eval serve classify \
        test test-unit test-integration lint type fmt docker-build docker-up docker-down clean

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
	 awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-20s\033[0m %s\n", $$1, $$2}'

install: ## Install core runtime deps
	$(PY) -m pip install -e .

install-dev: ## Install dev + test deps
	$(PY) -m pip install -e ".[dev]"

install-transformer: ## Install optional transformer extras (torch, transformers, sentence-transformers)
	$(PY) -m pip install -e ".[transformer]"

gen-data: ## Generate + clean the synthetic dataset
	$(PY) -m opsintent.cli gen-data

train: ## Train the default (tfidf_lr) model and persist it
	$(PY) -m opsintent.cli train

eval: ## Benchmark all available strategies -> docs/model_evaluation_report.md
	$(PY) -m opsintent.cli eval

classify: ## Classify a single query: make classify Q="FactSet batch failed"
	$(PY) -m opsintent.cli classify "$(Q)"

serve: ## Run the FastAPI server
	$(PY) -m opsintent.cli serve --port $(PORT)

test: ## Run the full test suite
	$(PY) -m pytest

test-unit: ## Run unit tests only
	$(PY) -m pytest -m unit

test-integration: ## Run integration tests only
	$(PY) -m pytest -m integration

lint: ## Lint with ruff
	$(PY) -m ruff check opsintent tests

fmt: ## Auto-fix lint issues
	$(PY) -m ruff check --fix opsintent tests

type: ## Type-check with mypy
	$(PY) -m mypy opsintent

docker-build: ## Build the Docker image
	docker build -f deploy/Dockerfile -t opsintent:latest .

docker-up: ## Start via docker-compose
	docker compose -f deploy/docker-compose.yml up --build

docker-down: ## Stop docker-compose
	docker compose -f deploy/docker-compose.yml down

clean: ## Remove generated artifacts
	rm -rf data/raw/* data/processed/* models/*.joblib models/metadata.json
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
