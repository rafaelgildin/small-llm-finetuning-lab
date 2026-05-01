# Agent Instructions

This repository is a small LLM fine-tuning lab. Keep changes focused on making the
portfolio project easier to run, verify, and explain.

## Project Goal

The current goal is to fine-tune `Qwen/Qwen2.5-0.5B-Instruct` on a small
instruction-following dataset and compare:

- base model prompting
- LoRA fine-tuning
- QLoRA fine-tuning in a later milestone

The active milestone is one successful LoRA run on Hugging Face Jobs using
`t4-small`, with metrics tracked in Trackio and the adapter pushed to the
Hugging Face Hub. Preserve this milestone unless the user explicitly changes it.

## Local Command Convention

Prefix shell commands with `rtk`.

Examples:

```bash
rtk git status
rtk uv pip install -e .
rtk python src/train.py --config configs/lora_100.yaml
```

Use `rg`/`rg --files` for searching when possible.

## Repo Map

- `README.md`: user-facing project narrative and run instructions.
- `pyproject.toml`: Python package metadata and dependencies.
- `src/train.py`: TRL `SFTTrainer` training entrypoint for LoRA and QLoRA.
- `src/inference.py`: deterministic base/adapted model inference over eval prompts.
- `src/plot_metrics.py`: converts `trainer_state.json` into CSV and loss plot.
- `src/estimate_cost.py`: simple HF Jobs cost calculator.
- `configs/lora_100.yaml`: active LoRA smoke-run config.
- `configs/qlora_100.yaml`: planned QLoRA config.
- `jobs/run_lora_hf_job.sh`: HF Jobs launcher for the active milestone.
- `jobs/run_qlora_hf_job.sh`: placeholder until LoRA is validated.
- `data/eval_prompts.jsonl`: evaluation prompts.
- `results/`: human-readable run notes and generated metrics artifacts.

## Development Guidelines

- Prefer small, readable scripts over framework-heavy abstractions.
- Keep config-driven behavior in YAML where it affects experiments.
- Keep default runs cheap and reproducible: small sample sizes, fixed seeds, and
  explicit model/dataset names.
- Do not hard-code secrets. Use `HF_TOKEN` and environment variables.
- Do not commit generated model weights, adapters, caches, or large outputs.
- Preserve deterministic inference defaults unless evaluating sampling behavior.
- When changing training behavior, update the matching config, launcher, and
  README instructions if the user-facing workflow changes.

## Hugging Face Jobs

- Treat `t4-small` as the default hardware for the first successful run.
- Keep the V1 target cost under `$2` unless the user approves a larger run.
- Check or update cost assumptions if hardware, runtime, or pricing changes.
- Launcher scripts should fail clearly when `HF_TOKEN` is missing.
- Track metrics in Trackio using `TRACKIO_SPACE_ID=rafagildin/trackio`.
- Push adapters to the Hub only through explicit config such as `push_to_hub`.

## Verification

For code changes, run the narrowest useful check:

```bash
rtk python -m compileall src
```

For training config or launcher changes, prefer a dry inspection first. Do not
launch paid HF Jobs unless the user asked for it or clearly approved it.

For result-processing changes, verify against an existing or sample
`trainer_state.json` before updating documented artifacts.

## Documentation Expectations

Keep the README portfolio-friendly:

- explain what was run
- include the model, dataset, hardware, and tracking destination
- record cost and runtime when known
- summarize before/after behavior with concrete examples
- keep future milestones clearly marked as planned instead of completed

When adding results, prefer concise reproducible notes in `results/` over vague
claims.
