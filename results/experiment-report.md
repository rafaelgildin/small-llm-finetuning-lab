# Experiment Report

This report captures the small LLM fine-tuning lab for
`Qwen/Qwen2.5-0.5B-Instruct`: the training setup, V1 pairwise evaluation, V2
held-out reference evaluation result, cost/runtime notes, and final conclusion.

## Training Setup

The project fine-tuned `Qwen/Qwen2.5-0.5B-Instruct` on
`yahma/alpaca-cleaned`. Both LoRA and QLoRA used the first 100 examples after a
deterministic seed-42 shuffle.

| Run | Method | Dataset | Examples | Hardware | Runtime | Cost / budget | Adapter |
| --- | --- | --- | ---: | --- | --- | --- | --- |
| `qwen2.5-0.5b-lora-100` | LoRA | `yahma/alpaca-cleaned` | 100 | `t4-small` | 4m 03s wall-clock; 41.01s train loop | ~$0.03 at $0.40/hour | [`rafagildin/small-llm-finetuning-lab-lora-100`](https://huggingface.co/rafagildin/small-llm-finetuning-lab-lora-100) |
| `qwen2.5-0.5b-qlora-100` | QLoRA | `yahma/alpaca-cleaned` | 100 | `t4-small` | 54.89s train loop | well under the $1 phase budget | [`rafagildin/small-llm-finetuning-lab-qlora-100`](https://huggingface.co/rafagildin/small-llm-finetuning-lab-qlora-100) |

Trackio was configured with `TRACKIO_SPACE_ID=rafagildin/trackio`. The adapters
were pushed to the Hugging Face Hub through the training configs.

## V1 Pairwise Result

V1 used a hand-written 30-prompt instruction-following set and a pairwise LLM
judge. It compared base outputs against each adapter output.

Artifacts:

- `results/evals/v1_pairwise_30_prompt/base_predictions.jsonl`
- `results/evals/v1_pairwise_30_prompt/lora_100_predictions.jsonl`
- `results/evals/v1_pairwise_30_prompt/qlora_100_predictions.jsonl`
- `results/evals/v1_pairwise_30_prompt/judge_lora_100.jsonl`
- `results/evals/v1_pairwise_30_prompt/judge_qlora_100.jsonl`

| Comparison | Base total | Candidate total | Candidate wins | Base wins | Ties |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base vs. LoRA 100 | 101 | 85 | 10 | 16 | 4 |
| Base vs. QLoRA 100 | 97 | 93 | 14 | 13 | 3 |

V1 showed LoRA 100 underperforming the base model. QLoRA 100 had a slight
win-count improvement, but the base model still had the higher total 1-5 judge
score. The best framing is a small directional QLoRA signal, not a broad model
quality claim.

## V2 Reference-Based Evaluation

V2 adds a stronger held-out evaluation:

- source dataset: `yahma/alpaca-cleaned`
- shuffle seed: `42`
- skipped training rows: first `100`
- evaluation rows: next `100`
- eval file: `data/alpaca_reference_eval_100.jsonl`
- results directory: `results/evals/v2_alpaca_reference_100/`

Each reference row contains:

```json
{
  "id": "alpaca_eval_0001",
  "instruction": "...",
  "input": "...",
  "prompt": "...",
  "reference_output": "..."
}
```

The judge evaluates one model answer at a time against the reference answer
using weighted boolean criteria:

| Criterion | Weight |
| --- | ---: |
| correctness | 0.40 |
| instruction_following | 0.25 |
| semantic_similarity | 0.20 |
| format_compliance | 0.10 |
| conciseness | 0.05 |

Python computes the final per-row score and
`src/summarize_reference_eval.py` produces `summary.json` with average score,
criterion pass rates, and score deltas vs. base.

Final V2 result:

| Model | Avg. score | Delta vs. base | Correctness | Instruction following | Semantic similarity | Format compliance | Conciseness |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 0.580 | 0.000 | 43% | 85% | 40% | 77% | 77% |
| LoRA 100 | 0.618 | +0.038 | 47% | 89% | 45% | 77% | 81% |
| QLoRA 100 | 0.571 | -0.009 | 43% | 81% | 43% | 71% | 79% |

V2 favored LoRA 100. It improved the held-out average score by 0.038 over the
base model and had better correctness, instruction-following,
semantic-similarity, and conciseness rates. QLoRA 100 did not improve the V2
average score.

The V2 source-of-truth files are:

- `base_predictions.jsonl`
- `lora_100_predictions.jsonl`
- `qlora_100_predictions.jsonl`
- `base_judge.jsonl`
- `lora_100_judge.jsonl`
- `qlora_100_judge.jsonl`
- `summary.json`

## Cost And Runtime Notes

The training runs were intentionally kept small. LoRA completed on `t4-small`
for roughly three cents using the observed wall-clock runtime and the $0.40/hour
assumption. QLoRA also completed well under the initial $1 phase budget.

V2 evaluation reused the already-trained adapters and did not launch new paid
Hugging Face Jobs. The OpenAI judge step requires `OPENAI_API_KEY` and produced
300 single-answer judgments.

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

## Final Conclusion

The project validates the fine-tuning and evaluation workflow. V1 showed mixed
quality results: LoRA 100 was worse than base, while QLoRA 100 had a small
win-count edge but lower total judge score.

The V2 evaluation gives a stronger held-out signal than the original pairwise
prompt set because it separates train and eval rows and judges each answer
against a reference output. On V2, LoRA 100 is the strongest result with a
modest average-score improvement over base. The dataset is still broad, so
results should be framed as instruction-following evaluation, not domain
mastery.
