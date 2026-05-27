# Evaluation Summary

This is a deterministic heuristic check over the five fixed eval prompts. It is useful
for a smoke-test signal, but it is not a broad benchmark.

- Base total: `13`
- LoRA total: `16`
- Delta: `3`
- Improved prompts: `2`
- Same prompts: `3`
- Regressed prompts: `0`

| Prompt | Base | LoRA | Delta | Result |
| --- | ---: | ---: | ---: | --- |
| `health_tips` | 2 | 4 | 2 | improved |
| `classification` | 1 | 1 | 0 | same |
| `explain_atom` | 4 | 5 | 1 | improved |
| `summarize` | 3 | 3 | 0 | same |
| `brainstorm` | 3 | 3 | 0 | same |

## Interpretation

The LoRA adapter shows a small positive signal on these checks, mostly from cleaner
health-tip and atom responses. The classification prompt is still not fixed, and
summarization is unchanged. Treat this as evidence that the fine-tune changed behavior
in some useful ways, not proof that the model is generally better.
