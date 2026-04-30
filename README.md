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

## Planned Artifacts

```text
results/
  lora_100/
    trainer_state.json
    log_history.csv
    loss_curve.png
    before_after.md
```

## Local Setup

```bash
uv venv
source .venv/bin/activate
uv pip install -e .
```

## Run Base Inference

```bash
python src/inference.py \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --prompts data/eval_prompts.jsonl \
  --output results/base_predictions.jsonl
```

## Run LoRA Training Locally

```bash
python src/train.py --config configs/lora_100.yaml
```

## Run LoRA Training on HF Jobs

Set your Hugging Face token first:

```bash
export HF_TOKEN=...
bash jobs/run_lora_hf_job.sh
```

## Trackio

Live metrics dashboard:

https://huggingface.co/spaces/rafagildin/trackio

## Cost Target

Current `t4-small` price checked with `hf jobs hardware`: `$0.40/hour`.

The V1 target is to keep the first successful LoRA run under `$2`.

