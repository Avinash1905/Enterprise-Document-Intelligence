.PHONY: help install lint format typecheck test coverage clean build

PYTHON ?= python
RUFF ?= ruff
MYPY ?= mypy
PYTEST ?= pytest

help: ## Show available make targets
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-16s\033[0m %s\n", $$1, $$2}'

install: ## Install package in editable mode with dev extras
	$(PYTHON) -m pip install -e ".[dev]"

lint: ## Run static linting checks
	$(RUFF) check src tests

format: ## Format code and sort imports
	$(RUFF) format src tests
	$(RUFF) check --fix src tests

typecheck: ## Run strict mypy type checking
	$(MYPY) src

test: ## Run test suite
	$(PYTEST)

coverage: ## Run tests with branch coverage report
	$(PYTEST) --cov=edi --cov-report=term-missing --cov-report=xml

build: ## Build sdist and wheel distributions
	$(PYTHON) -m build

clean: ## Remove build and cache artifacts
	rm -rf build dist .pytest_cache .mypy_cache .ruff_cache htmlcov coverage.xml .coverage
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	find . -type d -name "__pycache__" -exec rm -rf {} +
