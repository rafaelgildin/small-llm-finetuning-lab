#!/usr/bin/env bash
set -euo pipefail

if [[ -f .env ]]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi

if [[ -z "${HF_TOKEN:-}" ]]; then
  echo "HF_TOKEN is required so the adapter can be pushed to the Hub." >&2
  exit 1
fi

uv run hf jobs uv run \
  --flavor t4-small \
  --timeout 2h \
  --secrets HF_TOKEN \
  --env TRACKIO_SPACE_ID=rafagildin/trackio \
  --detach \
  src/train.py \
  --config configs/qlora_100.yaml
