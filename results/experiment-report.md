# Experiment Report

This report captures the full V1 experiment for `small-llm-finetuning-lab`: the
final result, the dataset choice, the runs, the commands used, and the timeline.

## Final Result

V1 validated the full low-cost fine-tuning workflow for
`Qwen/Qwen2.5-0.5B-Instruct`: Hugging Face Jobs training, LoRA and QLoRA
adapters, Hub publishing, deterministic inference, and LLM-as-judge evaluation.

QLoRA 100 slightly outperformed the base model by win-count on the expanded
30-prompt evaluation:

| Model | Training rows | Wins vs. base | Ties | Result |
| --- | ---: | ---: | ---: | --- |
| LoRA 100 | 100 | 10 vs. 16 base | 4 | Worse than base |
| QLoRA 100 | 100 | 14 vs. 13 base | 3 | Slight win-count improvement |

The current judge is pairwise. In the QLoRA comparison, QLoRA won slightly more
prompts by count, but base kept the higher total 1-5 judge score:

| Comparison | Base total | Candidate total | Candidate wins | Base wins | Ties |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base vs. LoRA 100 | 101 | 85 | 10 | 16 | 4 |
| Base vs. QLoRA 100 | 97 | 93 | 14 | 13 | 3 |

The best framing is a small directional win for QLoRA, not a broad claim that
the fine-tuned model is always better.

## Dataset

The training dataset is `yahma/alpaca-cleaned`, a cleaned general
instruction-following dataset derived from Alpaca-style examples. It contains
general tasks such as explaining, summarizing, rewriting, classifying, answering
questions, and brainstorming.

V1 intentionally used only 100 shuffled rows as a cheap smoke experiment. That
means the run is useful for validating the training and evaluation pipeline, not
for proving that generic Alpaca fine-tuning reliably improves an already
instruction-tuned model.

## Runs

| Run | Method | Dataset | Examples | Hardware | Runtime | Cost / budget | Adapter |
| --- | --- | --- | ---: | --- | --- | --- | --- |
| `qwen2.5-0.5b-lora-100` | LoRA | `yahma/alpaca-cleaned` | 100 | `t4-small` | 4m 03s wall-clock; 41.01s train loop | ~$0.03 at $0.40/hour | [`rafagildin/small-llm-finetuning-lab-lora-100`](https://huggingface.co/rafagildin/small-llm-finetuning-lab-lora-100) |
| `qwen2.5-0.5b-qlora-100` | QLoRA | `yahma/alpaca-cleaned` | 100 | `t4-small` | 54.89s train loop | well under the $1 phase budget | [`rafagildin/small-llm-finetuning-lab-qlora-100`](https://huggingface.co/rafagildin/small-llm-finetuning-lab-qlora-100) |

## Timeline

### 2026-05-01: LoRA 100 Completed

- HF Job: [`69f4ef5c98a8d679adfb8438`](https://huggingface.co/jobs/rafagildin/69f4ef5c98a8d679adfb8438)
- Adapter: [`rafagildin/small-llm-finetuning-lab-lora-100`](https://huggingface.co/rafagildin/small-llm-finetuning-lab-lora-100)
- Tracking: [Trackio](https://huggingface.co/spaces/rafagildin/trackio), [static run export](https://huggingface.co/spaces/rafagildin/small-llm-finetuning-lab-static-97567c)
- Runtime: 4m 03s wall-clock; 41.01s training loop
- Estimated cost: ~$0.03 at $0.40/hour
- Final train loss: `1.714`

### 2026-05-05: QLoRA 100 Failed

- HF Job: [`69f935e098a8d679adfb933c`](https://huggingface.co/jobs/rafagildin/69f935e098a8d679adfb933c)
- Status: failed before completing the first optimizer step
- Failure note: `results/training/qlora_100/failure.md`

The job failed with a mixed precision gradient-scaling error:

```text
NotImplementedError: "_amp_foreach_non_finite_check_and_unscale_cuda" not implemented for 'BFloat16'
```

The first retry on 2026-05-16 also failed with the same gradient-scaling path:
[`6a08c7263308d79117b91268`](https://huggingface.co/jobs/rafagildin/6a08c7263308d79117b91268).
The working fix was to disable Trainer-level `fp16` for QLoRA while keeping
4-bit bitsandbytes loading.

### 2026-05-16: QLoRA 100 Completed

- HF Job: [`6a08c84ce48bea4538ba0032`](https://huggingface.co/jobs/rafagildin/6a08c84ce48bea4538ba0032)
- Adapter: [`rafagildin/small-llm-finetuning-lab-qlora-100`](https://huggingface.co/rafagildin/small-llm-finetuning-lab-qlora-100)
- Training loop runtime: 54.89s
- Final train loss: `1.822`
- Adapter status: confirmed on the Hub with `adapter_model.safetensors`

Trackio initialized and uploaded local logs, but the job emitted a Trackio Space
client warning and a final Parquet warning while freezing the Space. Treat the
Hub adapter and HF Job logs as the source of truth for this run.

### 2026-05-25: V1 Conclusion

V1 is complete. The project validated cloud training, LoRA and QLoRA adapters,
Hub publishing, deterministic inference, and LLM judge evaluation. The model
quality result is mixed but directionally positive for QLoRA by win-count.

## Artifacts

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

## Next Step

Do not spend more on a larger generic Alpaca run yet. V2 should use a curated
200-500 example dataset focused on the v2 failure cases and a cleaner
absolute/rubric-based evaluator.
