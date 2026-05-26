# small-llm-finetuning-lab

Portfolio project for comparing simple fine-tuning approaches on a small open-source LLM using Hugging Face Jobs.

## Goal

Fine-tune `Qwen/Qwen2.5-0.5B-Instruct` on a small instruction-following dataset and compare:

- baseline prompting with the base model
- LoRA fine-tuning
- QLoRA fine-tuning in a later milestone

The first milestone is one successful LoRA run on Hugging Face Jobs using `t4-small`, with metrics tracked in Trackio and the adapter pushed to the Hugging Face Hub. The current evaluation milestone adds expanded prompts and an OpenAI LLM-as-judge comparison before spending more on cloud jobs.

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
| Judge | `gpt-4.1-nano-2025-04-14` with structured JSON output |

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

For the expanded v2 prompt set:

```bash
uv run python src/inference.py \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --prompts data/eval_prompts_v2.jsonl \
  --output results/v2/base_predictions.jsonl
```

## Run LoRA Adapter Inference

```bash
uv run python src/inference.py \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --adapter rafagildin/small-llm-finetuning-lab-lora-100 \
  --prompts data/eval_prompts.jsonl \
  --output results/lora_100/predictions.jsonl
```

For the expanded v2 prompt set:

```bash
uv run python src/inference.py \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --adapter rafagildin/small-llm-finetuning-lab-lora-100 \
  --prompts data/eval_prompts_v2.jsonl \
  --output results/v2/lora_100_predictions.jsonl
```

## Run LLM Judge Evaluation

Set `OPENAI_API_KEY` in `.env` or export it in the shell. The judge uses
`gpt-4.1-nano-2025-04-14` and writes JSONL, CSV, and Markdown summaries.

```bash
uv run python src/judge_predictions.py \
  --base results/base_predictions.jsonl \
  --candidate results/lora_100/predictions.jsonl \
  --candidate-label lora_100 \
  --output-jsonl results/judge_lora_100.jsonl \
  --output-csv results/judge_lora_100.csv \
  --output-md results/judge_lora_100.md
```

For the expanded v2 comparison:

```bash
uv run python src/judge_predictions.py \
  --base results/v2/base_predictions.jsonl \
  --candidate results/v2/lora_100_predictions.jsonl \
  --candidate-label lora_100 \
  --output-jsonl results/v2/judge_lora_100.jsonl \
  --output-csv results/v2/judge_lora_100.csv \
  --output-md results/v2/judge_lora_100.md
```

Validate matching prediction counts before comparing multiple adapters:

```bash
uv run python src/validate_results.py \
  results/v2/base_predictions.jsonl \
  results/v2/lora_100_predictions.jsonl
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

## Low-Cost HF Jobs

Run these only after the expanded inference and LLM judge pipeline works locally.
Both launchers use `t4-small`, require `HF_TOKEN`, track metrics in
`rafagildin/trackio`, and push adapters to the Hub.

```bash
bash jobs/run_qlora_hf_job.sh
bash jobs/run_lora_500_hf_job.sh
```

The QLoRA run uses `configs/qlora_100.yaml` and pushes to
`rafagildin/small-llm-finetuning-lab-qlora-100`. The larger LoRA run uses
`configs/lora_500.yaml` and pushes to
`rafagildin/small-llm-finetuning-lab-lora-500`. Keep the combined paid phase
under `$1`; skip the larger LoRA run if the expanded LoRA 100 evaluation is weak
or negative.

The first QLoRA 100 attempt failed on 2026-05-05 before producing an adapter.
See `results/qlora_100/failure.md`. A first retry on 2026-05-16 still hit the
same gradient-scaling path. The successful retry disabled Trainer-level `fp16`
for QLoRA while keeping 4-bit bitsandbytes loading, completed on `t4-small`, and
pushed the adapter to `rafagildin/small-llm-finetuning-lab-qlora-100`.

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

The OpenAI judge was stricter than the heuristic evaluator. On the expanded 30
prompt set, base scored 101 vs. LoRA 100 at 85, with 16 base wins, 10 LoRA wins,
and 4 ties. See `results/v2/judge_lora_100.md`.

The QLoRA 100 adapter was closer to the base model but still did not clearly
beat it. On the same expanded 30 prompt set, base scored 97 vs. QLoRA 100 at 93.
QLoRA won 14 prompts vs. 13 base wins, with 3 ties, but base kept a higher total
score because QLoRA had larger losses on some prompts. See
`results/v2/judge_qlora_100.md`.

## Final V1 Conclusion

V1 validates the full low-cost fine-tuning workflow: Hugging Face Jobs training,
LoRA and QLoRA adapters, Hub publishing, deterministic inference, and LLM judge
evaluation. The training pipeline worked, but 100 generic Alpaca examples were
not enough to reliably improve `Qwen/Qwen2.5-0.5B-Instruct`.

The practical conclusion is that the next improvement should be better curated
training data and targeted eval coverage, not simply another larger LoRA run.

## Progress Timeline

Use `results/progress.md` as the single timeline for completed results, planned
jobs, costs, runtimes, links, and evaluation artifacts.

## Trackio

Live metrics dashboard:

https://huggingface.co/spaces/rafagildin/trackio

## Cost Target

Current `t4-small` price checked with `hf jobs hardware`: `$0.40/hour`.

The V1 target is to keep the first successful LoRA run under `$2`.

The completed LoRA run stayed under that target at approximately `$0.03`.

The next paid phase is capped at `$1` total across QLoRA 100, optional LoRA 500,
and any retry buffer.

## Next Milestone

V1 is complete. A future V2 should start with a curated 200-500 example dataset
focused on the failure cases from the v2 judge results, then rerun the same
base, LoRA, and QLoRA comparison.
