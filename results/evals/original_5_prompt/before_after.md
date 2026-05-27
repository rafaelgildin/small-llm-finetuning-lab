# Before / After

Fixed prompt outputs from:

- base model: `Qwen/Qwen2.5-0.5B-Instruct`
- LoRA adapter: `rafagildin/small-llm-finetuning-lab-lora-100`

This is a 100-example smoke run, so the comparison is useful for workflow validation, not for claiming a broad quality gain.

## Summary

| Prompt | Result | Note |
| --- | --- | --- |
| `health_tips` | Improved | LoRA gave three concrete desk-work tips and avoided the base model's stray suggestion to check apps/social media during breaks. |
| `classification` | Still poor | Both outputs got the simple Python/Cobra question wrong, so this run did not fix factual instruction following. |
| `explain_atom` | Improved | LoRA removed the base model's confusing mass/unit claims and gave a simpler structure explanation. |
| `summarize` | Similar | Both outputs correctly summarized the sentence in one sentence. |
| `brainstorm` | Mixed | LoRA produced plausible project ideas, but it was not clearly better than the base output. |

## Examples

### Health Tips

Base output started with reasonable advice, but its first tip drifted into checking apps and social media. The LoRA output stayed closer to the request with breaks, posture, and healthy eating.

### Atom Explanation

The base output included distracting and incorrect mass details. The LoRA output used simpler language and focused on protons, neutrons, electrons, nucleus, and orbits.

### Classification

Both outputs failed the brief factual answer. The expected answer is `Python`; this remains an obvious gap after the small LoRA run.

### Summarization

Both outputs were concise and faithful. The adapter did not materially change this behavior.
