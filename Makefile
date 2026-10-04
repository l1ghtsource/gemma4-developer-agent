.DEFAULT_GOAL := help

UV ?= uv
RUN = $(UV) run --locked

.PHONY: help setup sync lint typecheck format format-check test check docs-check split-check pre-commit

help: ## Show the available commands.
	@awk 'BEGIN {FS = ":.*## "; printf "Available commands:\n"} /^[a-zA-Z_-]+:.*## / {printf "  make %-14s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

setup: sync ## Install dependencies and Git hooks.
	$(RUN) pre-commit install

sync: ## Install the exact locked dependencies.
	$(UV) sync --locked

lint: ## Check all maintained Python code with Ruff.
	$(RUN) ruff check .

typecheck: ## Check types with ty.
	$(RUN) ty check

format: ## Apply safe Ruff lint fixes and format Python code.
	$(RUN) ruff check --fix .
	$(RUN) ruff format .

format-check: ## Check Python formatting without changing files.
	$(RUN) ruff format --check .

test: ## Run the offline pytest suite.
	$(RUN) pytest

docs-check: ## Check maintained documents, links and source hashes.
	$(RUN) python -m scripts.check_project_docs

split-check: ## Verify the frozen split against local task data.
	$(RUN) python -m scripts.build_splits --check

check: lint format-check typecheck test docs-check ## Run all checks that do not need local task data.

pre-commit: ## Run the configured Git checks over the repository.
	$(RUN) pre-commit run --all-files
