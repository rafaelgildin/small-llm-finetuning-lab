# Progress

This is the detailed timeline for the small LLM fine-tuning lab. For the short
portfolio result, see `results/summary.md`.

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

## Result Artifacts

Original five-prompt eval:

- Base predictions: `results/evals/original_5_prompt/base_predictions.jsonl`
- LoRA 100 predictions: `results/evals/original_5_prompt/lora_100_predictions.jsonl`
- Before/after notes: `results/evals/original_5_prompt/before_after.md`
- Heuristic scores: `results/evals/original_5_prompt/heuristic_scores.csv`
- Heuristic summary: `results/evals/original_5_prompt/heuristic_summary.md`
- Judge summary: `results/evals/original_5_prompt/judge_lora_100.md`

Expanded 30-prompt eval:

- Base predictions: `results/evals/expanded_30_prompt/base_predictions.jsonl`
- LoRA 100 predictions: `results/evals/expanded_30_prompt/lora_100_predictions.jsonl`
- QLoRA 100 predictions: `results/evals/expanded_30_prompt/qlora_100_predictions.jsonl`
- LoRA judge summary: `results/evals/expanded_30_prompt/judge_lora_100.md`
- QLoRA judge summary: `results/evals/expanded_30_prompt/judge_qlora_100.md`

Training artifacts:

- LoRA 100: `results/training/lora_100/`
- QLoRA 100: `results/training/qlora_100/`

## LLM Judge Evaluation

- Script: `src/judge_predictions.py`
- Judge model: `gpt-4.1-nano-2025-04-14`
- Required secret: `OPENAI_API_KEY` in `.env` or the shell environment
- Output schema: winner (`base`, `candidate`, `tie`), base score `1-5`,
  candidate score `1-5`, and a short reason

Completed LoRA 100 judge outputs:

| Prompt set | Base total | LoRA 100 total | Delta | Base wins | LoRA wins | Ties |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original 5 prompts | 19 | 13 | -6 | 4 | 1 | 0 |
| Expanded v2, 30 prompts | 101 | 85 | -16 | 16 | 10 | 4 |

The expanded judge result was weak for LoRA 100, so no larger LoRA run was
launched.

Completed QLoRA 100 judge output:

| Prompt set | Base total | QLoRA 100 total | Delta | Base wins | QLoRA wins | Ties |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Expanded v2, 30 prompts | 97 | 93 | -4 | 13 | 14 | 3 |

## 2026-05-05: QLoRA 100 Failed

- HF Job: [`69f935e098a8d679adfb933c`](https://huggingface.co/jobs/rafagildin/69f935e098a8d679adfb933c)
- Hardware: Hugging Face Jobs `t4-small`
- Status: failed before completing the first optimizer step
- Failure note: `results/training/qlora_100/failure.md`
- Adapter status: no usable adapter produced; Hub repo contained no adapter weights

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

## 2026-05-25: V1 Conclusion

V1 is complete. The project validated the full low-cost workflow: Hugging Face
Jobs training, LoRA and QLoRA adapters, Hub publishing, deterministic inference,
and LLM judge evaluation.

The model-quality result is mixed but directionally positive for QLoRA by
win-count:

- LoRA 100 underperformed base by win-count: LoRA won `10` prompts, base won
  `16`, and `4` were ties.
- QLoRA 100 slightly outperformed base by win-count: QLoRA won `14` prompts,
  base won `13`, and `3` were ties.
- Base still had the higher total 1-5 judge score in the QLoRA comparison,
  `97` vs. QLoRA 100 `93`.

The next recommended milestone is not another larger generic adapter run. V2
should start with a curated 200-500 example dataset focused on the v2 failure
cases, then rerun the same base, LoRA, and QLoRA comparison.

## Result Checklist

- Base, LoRA 100, and QLoRA 100 prediction files should have matching prompt
  counts before comparison.
- Result docs should include concrete costs, runtimes, links, and limitations.
- Generated model weights, adapters, caches, and `outputs/` should stay out of git.
