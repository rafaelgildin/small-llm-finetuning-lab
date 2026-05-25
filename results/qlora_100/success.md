# QLoRA 100 Completed

- Run name: `qwen2.5-0.5b-qlora-100`
- HF Job: [`6a08c84ce48bea4538ba0032`](https://huggingface.co/jobs/rafagildin/6a08c84ce48bea4538ba0032)
- Completed: 2026-05-16
- Hardware: Hugging Face Jobs `t4-small`
- Adapter repo: [`rafagildin/small-llm-finetuning-lab-qlora-100`](https://huggingface.co/rafagildin/small-llm-finetuning-lab-qlora-100)
- Training loop runtime: 54.89s
- Final train loss: `1.822`

The completed adapter repo contains `adapter_model.safetensors`,
`adapter_config.json`, tokenizer files, and `training_args.bin`.

The successful retry disabled Trainer-level `fp16` for QLoRA. The model still
uses 4-bit bitsandbytes loading with float16 compute, but avoids the Accelerate
grad-scaler path that failed on BF16 gradients.
