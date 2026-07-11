# translation-bench-axolotl — orchestration entry points.
#
# Every target just calls the matching script in scripts/. Configuration lives in .env
# (see .env.example) and scripts/env.sh; nothing here hardcodes paths. Run `make` for help.

SHELL := /bin/bash

# AXOLOTL_PYTHON is resolved from the environment / .env for the `setup` target only
# (setup installs INTO that venv, so env.sh cannot be sourced first). Everything else
# sources scripts/env.sh and resolves it there.
AXOLOTL_VENV    ?= $(shell . ./.env 2>/dev/null; echo $${AXOLOTL_VENV})
AXOLOTL_PYTHON  ?= $(if $(AXOLOTL_VENV),$(AXOLOTL_VENV)/bin/python,python3)

.DEFAULT_GOAL := help

.PHONY: help setup preflight data serve baseline bf16 nvfp4 smoke compare all clean

help: ## Show this help
	@echo "translation-bench-axolotl — targets:"
	@grep -hE '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) \
	  | awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-10s\033[0m %s\n", $$1, $$2}'
	@echo
	@echo "Config comes from .env (see .env.example). AXOLOTL_PYTHON=$(AXOLOTL_PYTHON)"

setup: ## Install harness deps into the axolotl venv (jiwer, sacrebleu, datasets, requests)
	uv pip install -p "$(AXOLOTL_PYTHON)" -r requirements-harness.txt

preflight: ## Report GPUs / CUDA / axolotl+plugins / sm_120 NVFP4 fallback / HF access
	@$(AXOLOTL_PYTHON) scripts/preflight.py

data: ## Build data/train.jsonl from google/smol (en->ti)
	@bash scripts/build_data.sh

serve: ## Run the eval server in the foreground (Ctrl-C to stop)
	@bash scripts/serve.sh foreground

baseline: ## Eval the two pre-training baselines (bf16_base, nvfp4_base)
	@bash scripts/eval_base.sh both

bf16: ## Arm A: train + eval standard BF16 LoRA
	@bash scripts/run_bf16.sh

nvfp4: ## Arm B: train + merge + eval merge-aware NVFP4 LoRA
	@bash scripts/run_nvfp4.sh

smoke: ## End-to-end wiring smoke test (tiny MoE, no GPU-heavy path)
	@bash scripts/smoke.sh

compare: ## Build the comparison table from results/*.json
	@bash -c 'source scripts/env.sh && "$$AXOLOTL_PYTHON" -m eval.compare'

all: ## Full run: preflight -> data -> baselines -> both arms -> compare
	@bash scripts/run_all.sh

clean: ## Remove outputs/, results/, last_run_prepared/, server pid/log
	rm -rf outputs/ results/ last_run_prepared/ .server.pid .server.log
