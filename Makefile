.PHONY: help setup setup-dev train-lora-1 train-lora train-qlora create-v2-eval infer-base infer-lora infer-qlora infer-lora-one infer-v2 validate-v2 judge-base judge-lora judge-qlora judge-v2 summarize-v2 compile check

ifneq (,$(wildcard .env))
include .env
export
endif

MODEL := Qwen/Qwen2.5-0.5B-Instruct
LORA_ADAPTER := rafagildin/small-llm-finetuning-lab-lora-100
QLORA_ADAPTER := rafagildin/small-llm-finetuning-lab-qlora-100
V2_REFS := data/alpaca_reference_eval_100.jsonl
V2_DIR := results/evals/v2_alpaca_reference_100
SINGLE_PROMPTS := data/single_inference_prompt.jsonl
SINGLE_DIR := results/evals/single

help:
	@echo "Targets:"
	@echo "  setup            Install project dependencies"
	@echo "  setup-dev        Install project and notebook dependencies"
	@echo "  train-lora-1     Launch one-row LoRA Hugging Face smoke job"
	@echo "  train-lora       Launch LoRA Hugging Face Job"
	@echo "  train-qlora      Launch QLoRA Hugging Face Job"
	@echo "  create-v2-eval   Generate held-out Alpaca V2 eval set"
	@echo "  infer-v2         Run base, LoRA, and QLoRA V2 inference"
	@echo "  infer-lora-one   Run LoRA inference for one JSONL prompt"
	@echo "  validate-v2      Validate V2 prediction IDs"
	@echo "  judge-v2         Run all V2 OpenAI judge calls"
	@echo "  summarize-v2     Generate V2 summary.json"
	@echo "  check            Compile src and validate V2 predictions"

setup:
	uv sync

setup-dev:
	uv sync --group dev

train-lora-1:
	bash jobs/run_lora_1_hf_job.sh

train-lora:
	bash jobs/run_lora_hf_job.sh

train-qlora:
	bash jobs/run_qlora_hf_job.sh

create-v2-eval:
	uv run python src/create_alpaca_eval_set.py \
		--output $(V2_REFS) \
		--skip 100 \
		--limit 100

infer-base:
	uv run python src/inference.py \
		--model $(MODEL) \
		--prompts $(V2_REFS) \
		--output $(V2_DIR)/base_predictions.jsonl

infer-lora:
	uv run python src/inference.py \
		--model $(MODEL) \
		--adapter $(LORA_ADAPTER) \
		--prompts $(V2_REFS) \
		--output $(V2_DIR)/lora_100_predictions.jsonl

infer-lora-one:
	uv run python src/inference.py \
		--model $(MODEL) \
		--adapter $(LORA_ADAPTER) \
		--prompts $(SINGLE_PROMPTS) \
		--output $(SINGLE_DIR)/lora_example_prediction.jsonl

infer-qlora:
	uv run python src/inference.py \
		--model $(MODEL) \
		--adapter $(QLORA_ADAPTER) \
		--prompts $(V2_REFS) \
		--output $(V2_DIR)/qlora_100_predictions.jsonl

infer-v2: infer-base infer-lora infer-qlora

validate-v2:
	uv run python src/validate_results.py \
		$(V2_DIR)/base_predictions.jsonl \
		$(V2_DIR)/lora_100_predictions.jsonl \
		$(V2_DIR)/qlora_100_predictions.jsonl

judge-base:
	uv run python src/judge_against_reference.py \
		--references $(V2_REFS) \
		--predictions $(V2_DIR)/base_predictions.jsonl \
		--model-label base \
		--output $(V2_DIR)/base_judge.jsonl

judge-lora:
	uv run python src/judge_against_reference.py \
		--references $(V2_REFS) \
		--predictions $(V2_DIR)/lora_100_predictions.jsonl \
		--model-label lora_100 \
		--output $(V2_DIR)/lora_100_judge.jsonl

judge-qlora:
	uv run python src/judge_against_reference.py \
		--references $(V2_REFS) \
		--predictions $(V2_DIR)/qlora_100_predictions.jsonl \
		--model-label qlora_100 \
		--output $(V2_DIR)/qlora_100_judge.jsonl

judge-v2: judge-base judge-lora judge-qlora

summarize-v2:
	uv run python src/summarize_reference_eval.py \
		--base $(V2_DIR)/base_judge.jsonl \
		--lora $(V2_DIR)/lora_100_judge.jsonl \
		--qlora $(V2_DIR)/qlora_100_judge.jsonl \
		--output $(V2_DIR)/summary.json

compile:
	uv run python -m compileall src

check: compile validate-v2
