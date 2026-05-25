# QLoRA 100 Failed Attempt

- Run name: `qwen2.5-0.5b-qlora-100`
- HF Job: [`69f935e098a8d679adfb933c`](https://huggingface.co/jobs/rafagildin/69f935e098a8d679adfb933c)
- Started: 2026-05-05 00:12:16 UTC
- Hardware: Hugging Face Jobs `t4-small`
- Status: failed before completing the first optimizer step
- Adapter repo: [`rafagildin/small-llm-finetuning-lab-qlora-100`](https://huggingface.co/rafagildin/small-llm-finetuning-lab-qlora-100)

The adapter repo exists, but inspection after the failed job showed only
`.gitattributes` and no adapter weights. Treat this as no adapter produced.

The failure occurred during gradient scaling:

```text
NotImplementedError: "_amp_foreach_non_finite_check_and_unscale_cuda" not implemented for 'BFloat16'
```

The first retry on 2026-05-16 also failed with the same gradient-scaling path:
[`6a08c7263308d79117b91268`](https://huggingface.co/jobs/rafagildin/6a08c7263308d79117b91268).

The successful retry disabled Trainer-level `fp16` for QLoRA while keeping
4-bit bitsandbytes loading:
[`6a08c84ce48bea4538ba0032`](https://huggingface.co/jobs/rafagildin/6a08c84ce48bea4538ba0032).
