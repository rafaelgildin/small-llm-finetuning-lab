#!/usr/bin/env bash
set -euo pipefail

if [[ -z "${HF_TOKEN:-}" ]]; then
  echo "HF_TOKEN is required so the adapter can be pushed to the Hub." >&2
  exit 1
fi

hf jobs uv run src/train.py \
  --flavor t4-small \
  --timeout 2h \
  --secrets HF_TOKEN \
  --env TRACKIO_SPACE_ID=rafagildin/trackio \
  --detach

