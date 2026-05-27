# V1 Result Summary

V1 validated the full low-cost fine-tuning workflow for
`Qwen/Qwen2.5-0.5B-Instruct`: Hugging Face Jobs training, LoRA and QLoRA
adapters, Hub publishing, deterministic inference, and LLM-as-judge evaluation.

## Headline

QLoRA 100 slightly outperformed the base model by win-count on the expanded
30-prompt evaluation:

| Model | Training rows | Wins vs. base | Ties | Result |
| --- | ---: | ---: | ---: | --- |
| LoRA 100 | 100 | 10 vs. 16 base | 4 | Worse than base |
| QLoRA 100 | 100 | 14 vs. 13 base | 3 | Slight win-count improvement |

## Score Caveat

The current judge is pairwise. In the QLoRA comparison, QLoRA won slightly more
prompts by count, but base kept the higher total 1-5 judge score:

| Comparison | Base total | Candidate total | Candidate wins | Base wins | Ties |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base vs. LoRA 100 | 101 | 85 | 10 | 16 | 4 |
| Base vs. QLoRA 100 | 97 | 93 | 14 | 13 | 3 |

The best framing is a small directional win for QLoRA, not a broad claim that
the fine-tuned model is always better.

## Run Evidence

- LoRA 100 adapter: https://huggingface.co/rafagildin/small-llm-finetuning-lab-lora-100
- QLoRA 100 adapter: https://huggingface.co/rafagildin/small-llm-finetuning-lab-qlora-100
- LoRA 100 judge output: `results/evals/expanded_30_prompt/judge_lora_100.md`
- QLoRA 100 judge output: `results/evals/expanded_30_prompt/judge_qlora_100.md`
- Training timeline: `results/progress.md`

## Next Step

Do not spend more on a larger generic Alpaca run yet. V2 should use a curated
200-500 example dataset focused on the v2 failure cases and a cleaner
absolute/rubric-based evaluator.
