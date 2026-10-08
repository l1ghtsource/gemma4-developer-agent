.DEFAULT_GOAL := help
DATA_OUTPUT ?= data/pipelines/pilot-v2
DATA_LIMIT ?= 40
SCALE_OUTPUT ?= data/pipelines/github-scale-v1

ifeq ($(shell uname -s),Linux)
UV ?= $(if $(wildcard third_party/tools/uv/uv-x86_64-unknown-linux-gnu/uv),third_party/tools/uv/uv-x86_64-unknown-linux-gnu/uv,uv)
else
UV ?= uv
endif
RUN = $(UV) --no-config run --locked
EVAL_PYTHON = .venv-eval/bin/python
CUDA_VISIBLE_DEVICES ?= 2,3,4,5
GOLD_HEALTH_JOBS ?= 4

.PHONY: help setup sync lint typecheck format format-check test check docs-check split-check pre-commit runtime-setup runtime-check runtime-probe sandbox-build health-build sample-smoke gold-health gold-health-stock

help: ## Show the available commands.
	@awk 'BEGIN {FS = ":.*## "; printf "Available commands:\n"} /^[a-zA-Z_-]+:.*## / {printf "  make %-14s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

setup: sync ## Install dependencies and Git hooks.
	$(RUN) pre-commit install

sync: ## Install the exact locked dependencies.
	$(UV) --no-config sync --locked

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
	$(RUN) python -m scripts.quality.check_project_docs

split-check: ## Verify the frozen split against local task data.
	$(RUN) python -m scripts.validation.build_splits --check
	@if [ -d data/external317/snapshots ]; then $(RUN) python -m scripts.validation.external_split --check; fi

check: lint format-check typecheck test docs-check ## Run all checks that do not need local task data.

data-collect: ## Collect a bounded external-dev GitHub task pilot on the Mac.
	$(RUN) --extra mining python -m scripts.data_pipeline.run collect --output $(DATA_OUTPUT) --limit $(DATA_LIMIT)

data-verify: ## Verify normalized tasks in offline Linux CPU containers.
	$(RUN) --extra mining python -m scripts.data_pipeline.run verify --output $(DATA_OUTPUT) --limit 6

data-export: ## Export reviewed tasks with separate solver and evaluator payloads.
	$(RUN) --extra mining python -m scripts.data_pipeline.run export --output $(DATA_OUTPUT)

data-discover: ## Discover a broad Python repository pool with frozen owner splits.
	$(RUN) python -m scripts.data_pipeline.run discover --output $(SCALE_OUTPUT)

data-build: ## Launch persistent discovery, PR indexing and 2000 task-normalization attempts.
	$(RUN) --extra mining python -m scripts.data_pipeline.launch --output $(SCALE_OUTPUT) --pr-limit 100 --max-tasks 2000

pre-commit: ## Run the configured Git checks over the repository.
	$(RUN) pre-commit run --all-files

runtime-setup: ## Install the pinned Linux evaluator using the configured package mirror.
	bash runtime/setup.sh

runtime-check: ## Verify runtime assets and the complete model without inference.
	$(EVAL_PYTHON) -m scripts.runtime.runtime_tools

runtime-probe: ## Record native import, sample compiler and Docker checks in .runtime.
	$(RUN) python -m scripts.runtime.check_eval_runtime

sandbox-build: ## Build the organizer-equivalent sandbox from verified offline assets.
	bash runtime/build_sandbox.sh

sample-smoke: ## Run one official-sample dev compatibility probe and record it in .runtime.
	CUDA_VISIBLE_DEVICES=$(CUDA_VISIBLE_DEVICES) $(EVAL_PYTHON) -m scripts.runtime.run_sample

health-build: ## Build base-metadata dependency profiles and the supplemented local sandbox.
	$(RUN) python -m scripts.runtime.build_task_wheels --scope all
	bash runtime/build_health.sh
	bash runtime/build_health_py312.sh

gold-health: ## Audit all129 gold patches, CPU only; held-out details remain evaluator-only.
	$(EVAL_PYTHON) -m scripts.validation.gold_health --protocol gold_all --allow-heldout-health --jobs $(GOLD_HEALTH_JOBS) --image swebench-sandbox:gemma4-v28-health-py312 --wheel-profiles third_party/task-wheel-profiles-all-v1 --data-storage --isolate-httpbin-extras

gold-health-stock: ## Reproduce the unmodified supplied task-wheel environment, CPU only.
	$(EVAL_PYTHON) -m scripts.validation.gold_health --protocol gold_all --allow-heldout-health --jobs $(GOLD_HEALTH_JOBS) --data-storage
