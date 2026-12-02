#!/bin/sh
# Download Qwen/Qwen3.6-35B-A3B (BF16 safetensors) into models/bf16, resumable,
# eight shards at a time (CDN throughput varies a lot between files).
set -e
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
export SCRIPT_DIR
mkdir -p "$SCRIPT_DIR/../models/bf16"
cd "$SCRIPT_DIR/../models/bf16"
BASE=https://huggingface.co/Qwen/Qwen3.6-35B-A3B/resolve/main
export BASE
for f in config.json generation_config.json model.safetensors.index.json tokenizer.json tokenizer_config.json chat_template.jinja; do
  [ -s "$f" ] || curl -sSfL -o "$f" "$BASE/$f"
done
curl -s https://huggingface.co/api/models/Qwen/Qwen3.6-35B-A3B/tree/main |
  python3 -c 'import sys,json; [print(f["path"], f["size"]) for f in json.load(sys.stdin) if f["path"].endswith(".safetensors")]' |
  xargs -P 8 -L 1 sh -c '
    name=$0; size=$1
    if [ -f "$name" ] && [ "$(stat -c %s "$name")" = "$size" ]; then exit 0; fi
    echo "fetch $name ($size)"
    if python3 "$SCRIPT_DIR/fetch-parallel.py" --url "$BASE/$name" --out "$name" --size "$size" --connections 4 > "$name.log" 2>&1; then
      rm -f "$name.log"; echo "done $name"
    else
      echo "FAILED $name"
    fi
  '
echo all done
