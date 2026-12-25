#!/bin/sh
# Serve Mistral 5 Nano (text only) on http://127.0.0.1:8000/v1.
# Override the checkpoint with MODEL or pass extra serve.py flags after the defaults.
set -e
cd "$(dirname "$0")/.."
exec .venv/bin/python serve.py \
  --model "${MODEL:-$HOME/LLMs/Mistral5/repaired/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_XXS.gguf}" \
  --host 127.0.0.1 --port "${PORT:-8000}" \
  --capacity 8192 --expert-cache-gib 8 --io-backend auto \
  --temperature 1 --top-p 1 --top-k 0 \
  "$@"
