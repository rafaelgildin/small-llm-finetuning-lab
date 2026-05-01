# small-llm-finetuning-lab

Portfolio project for comparing simple fine-tuning approaches on a small open-source LLM using Hugging Face Jobs.

## Goal

Fine-tune `Qwen/Qwen2.5-0.5B-Instruct` on a small instruction-following dataset and compare:

- baseline prompting with the base model
- LoRA fine-tuning
- QLoRA fine-tuning in a later milestone

The first milestone is one successful LoRA run on Hugging Face Jobs using `t4-small`, with metrics tracked in Trackio and the adapter pushed to the Hugging Face Hub.

## V1 Stack

| Area | Choice |
| --- | --- |
| Base model | `Qwen/Qwen2.5-0.5B-Instruct` |
| Dataset | `yahma/alpaca-cleaned` |
| Smoke sample | 100 examples |
| Training | TRL `SFTTrainer` + PEFT LoRA |
| Compute | Hugging Face Jobs, `t4-small` |
| Tracking | Trackio Space: `rafagildin/trackio` |
| Output | LoRA adapter on the Hugging Face Hub |

## Completed LoRA Milestone

The first LoRA milestone completed on Hugging Face Jobs on 2026-05-01.

| Field | Value |
| --- | --- |
| Run name | `qwen2.5-0.5b-lora-100` |
| HF Job | [`69f4ef5c98a8d679adfb8438`](https://huggingface.co/jobs/rafagildin/69f4ef5c98a8d679adfb8438) |
| Base model | `Qwen/Qwen2.5-0.5B-Instruct` |
| Dataset | `yahma/alpaca-cleaned`, 100 shuffled training examples |
| Hardware | Hugging Face Jobs `t4-small` |
| Training | TRL `SFTTrainer` + PEFT LoRA, 1 epoch, 13 optimizer steps |
| Tracking | [Trackio Space](https://huggingface.co/spaces/rafagildin/trackio), [static run export](https://huggingface.co/spaces/rafagildin/small-llm-finetuning-lab-static-97567c) |
| Adapter | [`rafagildin/small-llm-finetuning-lab-lora-100`](https://huggingface.co/rafagildin/small-llm-finetuning-lab-lora-100) |
| Runtime | 4m 03s wall-clock; 41.01s training loop |
| Estimated cost | ~$0.03 at $0.40/hour |
| Final train loss | `1.714` |

Generated lightweight artifacts are checked in under `results/`:

```text
results/
  base_predictions.jsonl
  before_after.md
  runs.md
  lora_100/
    trainer_state.json
    log_history.csv
    loss_curve.png
    predictions.jsonl
```

## Local Setup

```bash
uv venv
source .venv/bin/activate
uv pip install -e .
```

## Run Base Inference

```bash
uv run python src/inference.py \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --prompts data/eval_prompts.jsonl \
  --output results/base_predictions.jsonl
```

## Run LoRA Adapter Inference

```bash
uv run python src/inference.py \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --adapter rafagildin/small-llm-finetuning-lab-lora-100 \
  --prompts data/eval_prompts.jsonl \
  --output results/lora_100/predictions.jsonl
```

## Run LoRA Training Locally

Use the tiny smoke config first:

```bash
uv run python src/train.py --config configs/lora_smoke_local.yaml
```

## Run LoRA Training on HF Jobs

Set your Hugging Face token first:

```bash
export HF_TOKEN=...
bash jobs/run_lora_hf_job.sh
```

The launcher uses `configs/lora_100.yaml`, `t4-small`, `TRACKIO_SPACE_ID=rafagildin/trackio`, and pushes the adapter to `rafagildin/small-llm-finetuning-lab-lora-100`.

## Plot Metrics

```bash
uv run python src/plot_metrics.py \
  --trainer-state results/lora_100/trainer_state.json \
  --output-dir results/lora_100
```

The generated loss plot is saved at `results/lora_100/loss_curve.png`.

## Before / After

The fixed prompt comparison is intentionally modest:

- Improved: desk-health tips and the simple atom explanation were cleaner after LoRA.
- Similar: one-sentence summarization was good for both base and adapter outputs.
- Not fixed: the brief Python/Cobra classification prompt remained wrong.
- Mixed: applied ML brainstorming changed, but not enough to claim a clear quality gain.

See `results/before_after.md` and the JSONL outputs for the concrete examples.

## Trackio

Live metrics dashboard:

https://huggingface.co/spaces/rafagildin/trackio

## Cost Target

Current `t4-small` price checked with `hf jobs hardware`: `$0.40/hour`.

The V1 target is to keep the first successful LoRA run under `$2`.

The completed LoRA run stayed under that target at approximately `$0.03`.

## Next Milestone

QLoRA remains planned. The placeholder config and launcher are present, but no QLoRA run is documented as completed yet.
