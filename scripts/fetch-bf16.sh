#!/bin/sh
# Download Qwen/Qwen3.6-35B-A3B (BF16 safetensors) into models/bf16, resumable.
set -e
cd "$(dirname "$0")/../models/bf16"
BASE=https://huggingface.co/Qwen/Qwen3.6-35B-A3B/resolve/main
for f in config.json generation_config.json model.safetensors.index.json tokenizer.json tokenizer_config.json chat_template.jinja; do
  [ -s "$f" ] || curl -sSfL -o "$f" "$BASE/$f"
done
curl -s https://huggingface.co/api/models/Qwen/Qwen3.6-35B-A3B/tree/main |
  python3 -c 'import sys,json; [print(f["path"], f["size"]) for f in json.load(sys.stdin) if f["path"].endswith(".safetensors")]' |
  while read -r name size; do
    if [ -f "$name" ] && [ "$(stat -c %s "$name")" = "$size" ]; then continue; fi
    echo "fetch $name ($size)"
    python3 /home/chris/Work/qwen-780m/scripts/fetch-parallel.py --url "$BASE/$name" --out "$name" --size "$size" --connections 6 > "$name.log" 2>&1
    rm -f "$name.log"
  done
echo all done
