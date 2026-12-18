# Offline by default; network/live targets are at the bottom. Design: docs/design.md.
.DEFAULT_GOAL := help
SHELL := /bin/bash
UV := uv run
TF_ENVS := dev prod

help:  ## List targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  %-16s %s\n",$$1,$$2}'

setup:  ## Install deps (locked)
	uv sync --locked

lint:  ## ruff lint + format check
	$(UV) ruff check .
	$(UV) ruff format --check .

typecheck:  ## pyright (strict on src/)
	$(UV) pyright

test:  ## pytest, network disabled
	$(UV) pytest

eval:  ## Offline eval from committed golden set + recordings (replay only)
	NRE_LLM_MODE=replay AWS_PROFILE= AWS_ACCESS_KEY_ID= $(UV) newsrel eval

golden-split:  ## Regenerate the deterministic dev/test split (data/golden/split.json)
	$(UV) newsrel golden split --seed 11

eval-fixture:  ## Offline eval on synthetic fixture (fictional companies)
	NRE_LLM_MODE=replay AWS_PROFILE= AWS_ACCESS_KEY_ID= $(UV) newsrel eval --fixture

report-check:  ## Fail if committed reports/README results drift from `make eval`
	git diff --exit-code -- reports/ README.md

tf-fmt:  ## terraform fmt check
	terraform fmt -check -recursive infra

tf-validate:  ## terraform init (no backend) + validate, every env
	@for e in $(TF_ENVS); do \
	  terraform -chdir=infra/envs/$$e init -backend=false -input=false >/dev/null && \
	  terraform -chdir=infra/envs/$$e validate || exit 1; done

ci: lint typecheck test eval-fixture eval report-check tf-fmt tf-validate  ## Everything CI runs

# ---- network / author steps (never in CI) ----
snapshot:  ## Pull public metadata (RSS + HN) for the 7-day window ending today
	$(UV) newsrel snapshot --days 7

golden-sample:  ## Draw the golden pairs + labeling batches from the snapshot
	$(UV) newsrel golden sample --n 360 --seed 7

bedrock-check:  ## Live: verify access + params for each model (cost < $0.01)
	NRE_LLM_MODE=live $(UV) newsrel bedrock check

record:  ## Live: record Bedrock responses for the golden set (budget-guarded)
	NRE_LLM_MODE=record $(UV) newsrel record --set golden --model haiku-4-5 --model sonnet-4-6

record-run:  ## Live: one full pipeline run over the snapshot with Haiku 4.5 (budget-guarded)
	NRE_LLM_MODE=record $(UV) newsrel run --from-snapshot --model haiku-4-5

budget:  ## Show the spend ledger
	$(UV) newsrel budget

# ---- distillation (docs/distill-plan.md); train/predict/bench need `uv sync --group distill` ----
distill-data:  ## NETWORK: history pool -> sample -> leakage filter -> T/K/G teacher batches
	$(UV) newsrel distill data

distill-teacher-merge:  ## Validate + merge teacher labels, agreement.json
	$(UV) newsrel distill teacher-merge

distill-train:  ## Train all students x seeds (hours; needs distill group)
	uv run --group distill newsrel distill train --student all --seeds 0,1,2 --sweep

distill-predict:  ## Score golden with all students -> evals/students/
	uv run --group distill newsrel distill predict --student all --set golden

distill-bench:  ## Latency/throughput of every student
	uv run --group distill newsrel distill bench --student all

distill-curve:  ## Learning curve: retrain tfidf-lr/mbert-base on 500/1000/2000/all labels x 3 seeds
	uv run --group distill newsrel distill curve

.PHONY: help setup lint typecheck test eval eval-fixture report-check tf-fmt tf-validate ci \
	snapshot golden-sample golden-split bedrock-check record record-run budget \
	distill-data distill-teacher-merge distill-train distill-predict distill-bench distill-curve
