# Runs

| Run | Method | Dataset | Examples | Hardware | Runtime | Cost | Adapter | Trackio |
| --- | --- | --- | ---: | --- | --- | --- | --- | --- |
| `qwen2.5-0.5b-lora-100` | LoRA | `yahma/alpaca-cleaned` | 100 | `t4-small` | 4m 03s wall-clock; 41.01s train loop | ~$0.03 at $0.40/hour | [`rafagildin/small-llm-finetuning-lab-lora-100`](https://huggingface.co/rafagildin/small-llm-finetuning-lab-lora-100) | [Trackio](https://huggingface.co/spaces/rafagildin/trackio) / [static run](https://huggingface.co/spaces/rafagildin/small-llm-finetuning-lab-static-97567c) |

## LoRA 100 Run

- HF Job: [`69f4ef5c98a8d679adfb8438`](https://huggingface.co/jobs/rafagildin/69f4ef5c98a8d679adfb8438)
- Started: 2026-05-01 18:22:20 UTC
- Completed: 2026-05-01 18:26:23 UTC, based on the adapter repo update time
- Final training loss: `1.714`
- Logged training losses: `1.932` at step 5, `1.570` at step 10
- Mean token accuracy: `0.6205` at the final training log
- Artifacts: `results/lora_100/trainer_state.json`, `results/lora_100/log_history.csv`, `results/lora_100/loss_curve.png`, `results/lora_100/predictions.jsonl`
