# Runs

| Run | Method | Dataset | Examples | Hardware | Runtime | Cost / budget | Adapter |
| --- | --- | --- | ---: | --- | --- | --- | --- |
| `qwen2.5-0.5b-lora-100` | LoRA | `yahma/alpaca-cleaned` | 100 | `t4-small` | 4m 03s wall-clock; 41.01s train loop | ~$0.03 at $0.40/hour | [`rafagildin/small-llm-finetuning-lab-lora-100`](https://huggingface.co/rafagildin/small-llm-finetuning-lab-lora-100) |
| `qwen2.5-0.5b-qlora-100` | QLoRA | `yahma/alpaca-cleaned` | 100 | `t4-small` | 54.89s train loop | well under the $1 phase budget | [`rafagildin/small-llm-finetuning-lab-qlora-100`](https://huggingface.co/rafagildin/small-llm-finetuning-lab-qlora-100) |

## LoRA 100 Run

- HF Job: [`69f4ef5c98a8d679adfb8438`](https://huggingface.co/jobs/rafagildin/69f4ef5c98a8d679adfb8438)
- Started: 2026-05-01 18:22:20 UTC
- Completed: 2026-05-01 18:26:23 UTC, based on the adapter repo update time
- Final training loss: `1.714`
- Logged training losses: `1.932` at step 5, `1.570` at step 10
- Mean token accuracy: `0.6205` at the final training log
- Artifacts: `results/training/lora_100/trainer_state.json`, `results/training/lora_100/log_history.csv`, `results/training/lora_100/loss_curve.png`
- Predictions: `results/evals/original_5_prompt/lora_100_predictions.jsonl`, `results/evals/expanded_30_prompt/lora_100_predictions.jsonl`

## QLoRA 100 Run

- Failed first job: [`69f935e098a8d679adfb933c`](https://huggingface.co/jobs/rafagildin/69f935e098a8d679adfb933c)
- Successful job: [`6a08c84ce48bea4538ba0032`](https://huggingface.co/jobs/rafagildin/6a08c84ce48bea4538ba0032)
- Final training loss: `1.822`
- Training loop runtime: 54.89s
- Adapter status: confirmed on the Hub with `adapter_model.safetensors`
- Artifacts: `results/training/qlora_100/failure.md`, `results/training/qlora_100/success.md`
- Predictions: `results/evals/expanded_30_prompt/qlora_100_predictions.jsonl`
