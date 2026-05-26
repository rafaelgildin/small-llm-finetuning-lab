# Progress

This is the single timeline for the small LLM fine-tuning lab. It keeps completed
results separate from planned runs.

## 2026-05-01: LoRA 100 Completed

- Model: `Qwen/Qwen2.5-0.5B-Instruct`
- Dataset: `yahma/alpaca-cleaned`, 100 shuffled examples
- Method: TRL `SFTTrainer` + PEFT LoRA
- Hardware: Hugging Face Jobs `t4-small`
- HF Job: [`69f4ef5c98a8d679adfb8438`](https://huggingface.co/jobs/rafagildin/69f4ef5c98a8d679adfb8438)
- Adapter: [`rafagildin/small-llm-finetuning-lab-lora-100`](https://huggingface.co/rafagildin/small-llm-finetuning-lab-lora-100)
- Tracking: [Trackio](https://huggingface.co/spaces/rafagildin/trackio), [static run export](https://huggingface.co/spaces/rafagildin/small-llm-finetuning-lab-static-97567c)
- Runtime: 4m 03s wall-clock; 41.01s training loop
- Estimated cost: ~$0.03 at $0.40/hour
- Final train loss: `1.714`

## Base And LoRA 100 Predictions

- Original five-prompt base predictions: `results/base_predictions.jsonl`
- Original five-prompt LoRA 100 predictions: `results/lora_100/predictions.jsonl`
- Before/after notes: `results/before_after.md`

The original five-prompt milestone is preserved. The expanded v2 prompt set is
`data/eval_prompts_v2.jsonl` and should be used for broader comparisons.

## Heuristic Evaluation

- Script: `src/evaluate_predictions.py`
- Scores: `results/evaluation_scores.csv`
- Summary: `results/evaluation_summary.md`

This is a deterministic smoke-test signal over the original five prompts. It is
not a broad benchmark.

## LLM Judge Evaluation

- Script: `src/judge_predictions.py`
- Judge model: `gpt-4.1-nano-2025-04-14`
- Required secret: `OPENAI_API_KEY` in `.env` or the shell environment
- Output schema: winner (`base`, `candidate`, `tie`), base score `1-5`,
  candidate score `1-5`, and a short reason

Lightweight judge artifacts:

- `results/judge_lora_100.jsonl`
- `results/judge_lora_100.csv`
- `results/judge_lora_100.md`
- `results/v2/base_predictions.jsonl`
- `results/v2/lora_100_predictions.jsonl`
- `results/v2/judge_lora_100.jsonl`
- `results/v2/judge_lora_100.csv`
- `results/v2/judge_lora_100.md`
- `results/v2/qlora_100_predictions.jsonl`
- `results/v2/judge_qlora_100.jsonl`
- `results/v2/judge_qlora_100.csv`
- `results/v2/judge_qlora_100.md`

Completed LoRA 100 judge outputs:

| Prompt set | Base total | LoRA 100 total | Delta | Base wins | LoRA wins | Ties |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original 5 prompts | 19 | 13 | -6 | 4 | 1 | 0 |
| Expanded v2, 30 prompts | 101 | 85 | -16 | 16 | 10 | 4 |

The expanded judge result is weak for LoRA 100, so the optional larger LoRA 500
paid job should be skipped unless there is a new reason to test it.

Completed QLoRA 100 judge output:

| Prompt set | Base total | QLoRA 100 total | Delta | Base wins | QLoRA wins | Ties |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Expanded v2, 30 prompts | 97 | 93 | -4 | 13 | 14 | 3 |

## 2026-05-05: QLoRA 100 Failed

- HF Job: [`69f935e098a8d679adfb933c`](https://huggingface.co/jobs/rafagildin/69f935e098a8d679adfb933c)
- Hardware: Hugging Face Jobs `t4-small`
- Status: failed before completing the first optimizer step
- Failure note: `results/qlora_100/failure.md`
- Adapter status: no usable adapter produced; Hub repo contains no adapter weights

The job failed with a mixed precision gradient-scaling error:

```text
NotImplementedError: "_amp_foreach_non_finite_check_and_unscale_cuda" not implemented for 'BFloat16'
```

The first retry on 2026-05-16 also failed with the same gradient-scaling path:
[`6a08c7263308d79117b91268`](https://huggingface.co/jobs/rafagildin/6a08c7263308d79117b91268).
The working fix was to disable Trainer-level `fp16` for QLoRA while keeping
4-bit bitsandbytes loading.

## 2026-05-16: QLoRA 100 Completed

- HF Job: [`6a08c84ce48bea4538ba0032`](https://huggingface.co/jobs/rafagildin/6a08c84ce48bea4538ba0032)
- Hardware: Hugging Face Jobs `t4-small`
- Adapter: [`rafagildin/small-llm-finetuning-lab-qlora-100`](https://huggingface.co/rafagildin/small-llm-finetuning-lab-qlora-100)
- Training loop runtime: 54.89s
- Final train loss: `1.822`
- Adapter status: confirmed on the Hub with `adapter_model.safetensors`

Trackio initialized and uploaded local logs, but the job emitted a Trackio Space
client warning and a final Parquet warning while freezing the Space. Treat the
Hub adapter and HF Job logs as the source of truth for this run.

## Planned Paid Jobs

Use `t4-small` and keep total spend for this phase under `$1`.

| Run | Config | Launcher | Status | Budget note |
| --- | --- | --- | --- | --- |
| QLoRA 100 | `configs/qlora_100.yaml` | `jobs/run_qlora_hf_job.sh` | Completed on retry | Training loop 54.89s; total job cost still well under `$1` phase cap |
| LoRA 500 | `configs/lora_500.yaml` | `jobs/run_lora_500_hf_job.sh` | Skipped | Skip because LoRA 100 v2 judge was negative |

Skip the LoRA 500 run if the expanded LoRA 100 judge result is weak or negative
and there is no clear reason to spend the retry budget.

## 2026-05-25: V1 Conclusion

V1 is complete. The project validated the full low-cost workflow: Hugging Face
Jobs training, LoRA and QLoRA adapters, Hub publishing, deterministic inference,
and LLM judge evaluation.

The model-quality result is mixed:

- LoRA 100 underperformed the base model on the expanded judge eval: base `101`
  vs. LoRA 100 `85`.
- QLoRA 100 was closer, but still did not clearly beat base: base `97` vs.
  QLoRA 100 `93`.
- QLoRA won slightly more prompts than base, `14` vs. `13`, but base had the
  higher total score because QLoRA had larger losses on some prompts.

The next recommended milestone is not another larger adapter run. V2 should
start with a curated 200-500 example dataset focused on the v2 failure cases,
then rerun the same base, LoRA, and QLoRA comparison.

## Result Checklist

- Base, LoRA 100, and QLoRA 100 prediction files should have matching
  prompt counts before comparison.
- Result docs should include concrete costs, runtimes, links, and limitations.
- Generated model weights, adapters, caches, and `outputs/` should stay out of git.
