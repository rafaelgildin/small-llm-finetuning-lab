# small-llm-finetuning-lab

Portfolio project for comparing low-cost fine-tuning approaches on a small
open-source LLM using Hugging Face Jobs.

## Goal

Fine-tune `Qwen/Qwen2.5-0.5B-Instruct` on a small instruction-following dataset
and compare:

- baseline prompting with the base model
- LoRA fine-tuning
- QLoRA fine-tuning

V1 is complete. It validates the full workflow: cloud training, adapter
publishing, deterministic inference, and LLM-as-judge evaluation.

## V1 Stack

| Area | Choice |
| --- | --- |
| Base model | `Qwen/Qwen2.5-0.5B-Instruct` |
| Training dataset | `yahma/alpaca-cleaned` |
| Training sample | 100 shuffled examples |
| Training | TRL `SFTTrainer` + PEFT LoRA / QLoRA |
| Compute | Hugging Face Jobs, `t4-small` |
| Tracking | Trackio Space: `rafagildin/trackio` |
| Judge | `gpt-4.1-nano-2025-04-14` with structured JSON output |

## Final Result

On the expanded 30-prompt evaluation, LoRA 100 underperformed the base model.
QLoRA 100 was the strongest adapter result by win-count: QLoRA won 14 prompts,
base won 13, and 3 were ties.

| Model | Training rows | Wins vs. base | Ties | Result |
| --- | ---: | ---: | ---: | --- |
| LoRA 100 | 100 | 10 vs. 16 base | 4 | Worse than base |
| QLoRA 100 | 100 | 14 vs. 13 base | 3 | Slight win-count improvement |

This is a small directional win, not a broad claim that the fine-tuned model is
always better. The total 1-5 judge score still favored base in the QLoRA
comparison, 97 vs. 93, because QLoRA had larger losses on some prompts.

See `results/summary.md` for the concise final result and `results/progress.md`
for the full timeline.

## Completed Runs

| Run | Method | Dataset | Examples | Hardware | Runtime | Cost / budget |
| --- | --- | --- | ---: | --- | --- | --- |
| `qwen2.5-0.5b-lora-100` | LoRA | `yahma/alpaca-cleaned` | 100 | `t4-small` | 4m 03s wall-clock; 41.01s train loop | ~$0.03 |
| `qwen2.5-0.5b-qlora-100` | QLoRA | `yahma/alpaca-cleaned` | 100 | `t4-small` | 54.89s train loop | well under the $1 phase budget |

Adapters:

- LoRA 100: https://huggingface.co/rafagildin/small-llm-finetuning-lab-lora-100
- QLoRA 100: https://huggingface.co/rafagildin/small-llm-finetuning-lab-qlora-100

## Local Setup

```bash
uv venv
source .venv/bin/activate
uv pip install -e .
```

## Run Inference

Base model on the expanded prompt set:

```bash
uv run python src/inference.py \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --prompts data/eval_prompts_v2.jsonl \
  --output results/evals/expanded_30_prompt/base_predictions.jsonl
```

LoRA adapter:

```bash
uv run python src/inference.py \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --adapter rafagildin/small-llm-finetuning-lab-lora-100 \
  --prompts data/eval_prompts_v2.jsonl \
  --output results/evals/expanded_30_prompt/lora_100_predictions.jsonl
```

QLoRA adapter:

```bash
uv run python src/inference.py \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --adapter rafagildin/small-llm-finetuning-lab-qlora-100 \
  --prompts data/eval_prompts_v2.jsonl \
  --output results/evals/expanded_30_prompt/qlora_100_predictions.jsonl
```

## Run Evaluation

Set `OPENAI_API_KEY` in `.env` or export it in the shell. The judge writes JSONL,
CSV, and Markdown summaries.

```bash
uv run python src/validate_results.py \
  results/evals/expanded_30_prompt/base_predictions.jsonl \
  results/evals/expanded_30_prompt/lora_100_predictions.jsonl \
  results/evals/expanded_30_prompt/qlora_100_predictions.jsonl
```

```bash
uv run python src/judge_predictions.py \
  --base results/evals/expanded_30_prompt/base_predictions.jsonl \
  --candidate results/evals/expanded_30_prompt/lora_100_predictions.jsonl \
  --candidate-label lora_100 \
  --output-jsonl results/evals/expanded_30_prompt/judge_lora_100.jsonl \
  --output-csv results/evals/expanded_30_prompt/judge_lora_100.csv \
  --output-md results/evals/expanded_30_prompt/judge_lora_100.md
```

```bash
uv run python src/judge_predictions.py \
  --base results/evals/expanded_30_prompt/base_predictions.jsonl \
  --candidate results/evals/expanded_30_prompt/qlora_100_predictions.jsonl \
  --candidate-label qlora_100 \
  --output-jsonl results/evals/expanded_30_prompt/judge_qlora_100.jsonl \
  --output-csv results/evals/expanded_30_prompt/judge_qlora_100.csv \
  --output-md results/evals/expanded_30_prompt/judge_qlora_100.md
```

## Run Training

Local smoke run:

```bash
uv run python src/train.py --config configs/lora_smoke_local.yaml
```

HF Jobs launchers require `HF_TOKEN`:

```bash
export HF_TOKEN=...
bash jobs/run_lora_hf_job.sh
bash jobs/run_qlora_hf_job.sh
```

Both launchers use `t4-small`, track metrics in `rafagildin/trackio`, and push
adapters to the Hugging Face Hub.

## Results Layout

```text
results/
  summary.md
  progress.md
  runs.md
  evals/
    original_5_prompt/
    expanded_30_prompt/
  training/
    lora_100/
    qlora_100/
```

## Next Milestone

V2 should start with a curated 200-500 example dataset focused on the v2 failure
cases, then rerun the same base, LoRA, and QLoRA comparison with a cleaner
absolute/rubric-based evaluator.
