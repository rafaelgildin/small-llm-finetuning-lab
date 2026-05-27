# small-llm-finetuning-lab

A portfolio experiment about one practical question:

> Can a cheap LoRA or QLoRA fine-tune make a small instruction-tuned model better
> than the base model?

The project uses `Qwen/Qwen2.5-0.5B-Instruct`, Hugging Face Jobs, Trackio,
LoRA/QLoRA adapters, deterministic inference, and an LLM-as-judge evaluation.

## What This Project Is About

This is not a benchmark-scale training project. It is a small, reproducible lab
for testing the full fine-tuning workflow end to end:

- choose a small open-source instruct model
- train low-cost LoRA and QLoRA adapters
- publish adapters to the Hugging Face Hub
- run the same evaluation prompts against base and fine-tuned models
- compare whether fine-tuning actually improves the model

The goal was to validate the process and learn what kind of signal a very small
fine-tuning run can produce.

## Dataset

The training dataset is `yahma/alpaca-cleaned`, a cleaned general
instruction-following dataset. It contains examples for tasks like answering
questions, explaining concepts, summarizing, rewriting, classifying, and
brainstorming.

V1 intentionally used only 100 shuffled rows. That makes it a cheap smoke
experiment, not a claim that 100 generic Alpaca rows are enough to reliably
improve an already instruction-tuned model.

This distinction matters: the base model is already `Qwen2.5-0.5B-Instruct`.
Fine-tuning generic instruction data on top of an already instruction-tuned
model is harder to justify than fine-tuning on a focused task, format, tone, or
domain-specific behavior.

## Experiment Design

The comparison was:

| Variant | Description |
| --- | --- |
| Base | `Qwen/Qwen2.5-0.5B-Instruct` without an adapter |
| LoRA 100 | LoRA adapter trained on 100 Alpaca-cleaned examples |
| QLoRA 100 | 4-bit QLoRA adapter trained on the same 100-example setup |

Evaluation used an expanded 30-prompt set covering general instruction-following
tasks: concise rewriting, classification, simple explanations, JSON/YAML
formatting, safety response, summarization, translation, and lightweight ML
questions.

## Final Result

LoRA 100 underperformed the base model. QLoRA 100 was the strongest adapter
result by win-count:

| Model | Training rows | Wins vs. base | Ties | Result |
| --- | ---: | ---: | ---: | --- |
| LoRA 100 | 100 | 10 vs. 16 base | 4 | Worse than base |
| QLoRA 100 | 100 | 14 vs. 13 base | 3 | Slight win-count improvement |

The QLoRA result is a small directional win, not a broad claim that the
fine-tuned model is always better. The total 1-5 judge score still favored the
base model in the QLoRA comparison, 97 vs. 93, because QLoRA had larger losses
on some prompts.

## What Happened

LoRA completed successfully on Hugging Face Jobs and pushed an adapter to the
Hub. QLoRA initially failed with a BF16/fp16 gradient-scaling issue, then
completed after disabling Trainer-level `fp16` while keeping 4-bit bitsandbytes
loading.

Both adapters were evaluated against the same base model outputs. The final
result showed that the pipeline works, but generic 100-row fine-tuning is not
enough to claim a strong model-quality improvement.

## What I Learned

Fine-tuning is easier to justify when the target is behavior, format, tone, or a
repeated workflow. It is weaker as a way to teach general facts or broad
knowledge, especially when the base model is already instruction-tuned.

For a stronger V2, the next step is not simply “more Alpaca rows.” It should be
a curated 200-500 example dataset focused on the observed failure cases, plus a
cleaner absolute/rubric-based evaluator.

## Evidence

- Full experiment report and command history: `results/experiment-report.md`
- LoRA 100 adapter: https://huggingface.co/rafagildin/small-llm-finetuning-lab-lora-100
- QLoRA 100 adapter: https://huggingface.co/rafagildin/small-llm-finetuning-lab-qlora-100
- Trackio dashboard: https://huggingface.co/spaces/rafagildin/trackio

## Repository Map

```text
configs/      Training configs for LoRA, QLoRA, and local smoke runs
data/         Evaluation prompts
jobs/         Hugging Face Jobs launchers
src/          Training, inference, evaluation, validation, and plotting scripts
results/      Final report, raw eval outputs, and training artifacts
```

## Commands

Local setup:

```bash
uv venv
source .venv/bin/activate
uv pip install -e .
```

Local smoke training:

```bash
uv run python src/train.py --config configs/lora_smoke_local.yaml
```

HF Jobs training:

```bash
export HF_TOKEN=...
bash jobs/run_lora_hf_job.sh
bash jobs/run_qlora_hf_job.sh
```

Base inference on the expanded prompt set:

```bash
uv run python src/inference.py \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --prompts data/eval_prompts_v2.jsonl \
  --output results/evals/expanded_30_prompt/base_predictions.jsonl
```

LoRA inference:

```bash
uv run python src/inference.py \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --adapter rafagildin/small-llm-finetuning-lab-lora-100 \
  --prompts data/eval_prompts_v2.jsonl \
  --output results/evals/expanded_30_prompt/lora_100_predictions.jsonl
```

QLoRA inference:

```bash
uv run python src/inference.py \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --adapter rafagildin/small-llm-finetuning-lab-qlora-100 \
  --prompts data/eval_prompts_v2.jsonl \
  --output results/evals/expanded_30_prompt/qlora_100_predictions.jsonl
```

Validate matching prediction IDs:

```bash
uv run python src/validate_results.py \
  results/evals/expanded_30_prompt/base_predictions.jsonl \
  results/evals/expanded_30_prompt/lora_100_predictions.jsonl \
  results/evals/expanded_30_prompt/qlora_100_predictions.jsonl
```

Judge LoRA vs. base:

```bash
uv run python src/judge_predictions.py \
  --base results/evals/expanded_30_prompt/base_predictions.jsonl \
  --candidate results/evals/expanded_30_prompt/lora_100_predictions.jsonl \
  --candidate-label lora_100 \
  --output-jsonl results/evals/expanded_30_prompt/judge_lora_100.jsonl \
  --output-csv results/evals/expanded_30_prompt/judge_lora_100.csv \
  --output-md results/evals/expanded_30_prompt/judge_lora_100.md
```

Judge QLoRA vs. base:

```bash
uv run python src/judge_predictions.py \
  --base results/evals/expanded_30_prompt/base_predictions.jsonl \
  --candidate results/evals/expanded_30_prompt/qlora_100_predictions.jsonl \
  --candidate-label qlora_100 \
  --output-jsonl results/evals/expanded_30_prompt/judge_qlora_100.jsonl \
  --output-csv results/evals/expanded_30_prompt/judge_qlora_100.csv \
  --output-md results/evals/expanded_30_prompt/judge_qlora_100.md
```
