# small-llm-finetuning-lab

![Small LLM fine-tuning lab overview](artifacts/small-llm-finetuning-lab-overview.png)

A portfolio experiment about one practical question:

> Can a cheap LoRA or QLoRA fine-tune make a small instruction-tuned model better
> than the base model?

The project uses `Qwen/Qwen2.5-0.5B-Instruct`, Hugging Face Jobs, Trackio,
LoRA/QLoRA adapters, deterministic inference, and LLM-as-judge evaluation.

## Video Walkthrough

A full walkthrough of the project, including the goal, repository structure, training workflow, notebook analysis, and final evaluation results.

| # | Thumbnail | Video | Duration |
|---|-----------|-------|----------|
| 1 | <a href="https://youtu.be/5eZPYaE8t8g"><img src="artifacts/small-llm-finetuning-lab-overview.png" alt="Small LLM Fine-Tuning Lab" width="250"></a> | [Small LLM Fine-Tuning Lab: Base vs LoRA vs QLoRA on Qwen2.5-0.5B](https://youtu.be/5eZPYaE8t8g) | Full walkthrough |

## Prerequisites

- Python 3.10+
- `uv`: https://docs.astral.sh/uv/getting-started/installation/
- Hugging Face account and token for HF Jobs
- OpenAI API key for the optional LLM judge

## What Was Trained

The training dataset is `yahma/alpaca-cleaned`, a general instruction-following
dataset. Both adapters used the same deterministic shuffle seed and the first
100 shuffled examples:

| Variant | Description |
| --- | --- |
| Base | `Qwen/Qwen2.5-0.5B-Instruct` without an adapter |
| LoRA 100 | LoRA adapter trained on 100 Alpaca-cleaned examples |
| QLoRA 100 | 4-bit QLoRA adapter trained on the same 100-example setup |

## Evaluation Releases

| Release | Purpose | Artifacts |
| --- | --- | --- |
| V1 | Pairwise 30-prompt comparison of base vs. each adapter | `results/evals/v1_pairwise_30_prompt/` |
| V2 | Held-out Alpaca reference evaluation with weighted boolean scoring | `results/evals/v2_alpaca_reference_100/` |

V1 asks which answer is better for a small hand-written prompt set. V2 asks
whether each model's answer is closer to held-out Alpaca reference answers than
the base model. V2 uses rows 101-200 after the same seed-42 shuffle, keeping the
100 training rows and 100 evaluation rows separated.

## Evaluation Metrics

V2 uses an LLM judge to compare each model answer against a held-out Alpaca
reference answer. The judge returns five boolean checks:

| Metric | Weight | Meaning |
| --- | ---: | --- |
| Correctness | 40% | Is the answer materially correct? |
| Instruction following | 25% | Did it do what the prompt asked? |
| Semantic similarity | 20% | Is it close to the reference answer meaning? |
| Format compliance | 10% | Did it follow the expected format? |
| Conciseness | 5% | Is it not unnecessarily verbose? |

The final score is a weighted average of those checks. Correctness gets the
largest weight because a fluent answer is not useful if it is wrong.

## Final Results

V1 used a pairwise 30-prompt judge. QLoRA 100 had a small win-count edge over
the base model, while LoRA 100 underperformed:

| Model | Training rows | Wins vs. base | Ties | Total judge score | Result |
| --- | ---: | ---: | ---: | ---: | --- |
| LoRA 100 | 100 | 10 vs. 16 base | 4 | 85 vs. 101 base | Worse than base |
| QLoRA 100 | 100 | 14 vs. 13 base | 3 | 93 vs. 97 base | Slight win-count improvement |

V2 used 100 held-out Alpaca examples and scored each model against the reference
answer with a weighted boolean rubric:

| Model | Avg. score | Delta vs. base | Correctness | Instruction following | Semantic similarity |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | 0.580 | 0.000 | 43% | 85% | 40% |
| LoRA 100 | 0.618 | +0.038 | 47% | 89% | 45% |
| QLoRA 100 | 0.571 | -0.009 | 43% | 81% | 43% |

The strongest V2 result is LoRA 100. It modestly improved held-out reference
score, correctness rate, instruction-following rate, and semantic-similarity
rate over the base model. QLoRA 100 did not improve the V2 average score.

## What This Project Proves

- The project validates the full fine-tuning workflow and shows a LoRA improvement on the V2 evaluation.
- Hugging Face Jobs can train and publish small LoRA and QLoRA adapters cheaply.
- Trackio can capture training metrics for the run.
- Deterministic inference can compare base and adapter outputs on the same IDs.
- JSONL/JSON artifacts can support repeatable pairwise and reference-based
  evaluation.

## Evidence

- Full experiment report: `results/experiment-report.md`
- LoRA 100 adapter: https://huggingface.co/rafagildin/small-llm-finetuning-lab-lora-100
- QLoRA 100 adapter: https://huggingface.co/rafagildin/small-llm-finetuning-lab-qlora-100
- Trackio dashboard: https://huggingface.co/spaces/rafagildin/trackio

## Repository Map

```text
configs/      Training configs for LoRA, QLoRA, and local smoke runs
data/         Evaluation prompts and held-out Alpaca references
jobs/         Hugging Face Jobs launchers
notebooks/   Exploratory analysis notebooks for evaluation results
src/          Training, inference, evaluation, validation, and plotting scripts
results/      Final report, raw eval outputs, and training artifacts
```

## Commands

Local setup:

```bash
make setup
cp .env.example .env
uv run hf auth login
```

HF Jobs training:

```bash
make train-lora-1
make train-lora
make train-qlora
```

Generate the held-out V2 eval set:

```bash
make create-v2-eval
```

Run V2 inference:

```bash
make infer-v2
```

Validate matching prediction IDs:

```bash
make validate-v2
```

Judge against held-out references:

```bash
make judge-v2
```

Summarize V2:

```bash
make summarize-v2
```

Run cheap local checks:

```bash
make check
```
