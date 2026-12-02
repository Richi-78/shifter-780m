#!/bin/sh
# Quality and speed of one checkpoint/mode on this machine.
#   scripts/eval.sh NAME MODEL.gguf [--a4]   -> results/NAME.txt
# Perplexity: WikiText-2 test, ctx 512, first $CHUNKS chunks (llama-perplexity
# convention: score the second half of each chunk). Speed: prefill of the
# 1000/4000-token fixtures, decode of 128 tokens after a 1500-token prompt.
set -e
NAME=$1; MODEL=$2; shift 2
CHUNKS=${CHUNKS:-80}
cd "$(dirname "$0")/.."
mkdir -p results
OUT=results/$NAME.txt
LOCK="${BENCH_LOCK:+flock -w 3600 $BENCH_LOCK}"
{
  echo "# $NAME: $MODEL $*  ($(date -Is))"
  $LOCK build/engine --model "$MODEL" "$@" --ppl models/eval/wiki.test.u32 --ppl-ctx 512 --ppl-chunks "$CHUNKS" 2>/dev/null
  for n in 1000 4000; do
    $LOCK build/engine --model "$MODEL" "$@" --ids "$(cat build/ids$n.txt)" --prefill --gen 1 2>&1 | grep '^prefill'
  done
  IDS=$(cut -d, -f1-1500 build/ids4000.txt)
  $LOCK build/engine --model "$MODEL" "$@" --ids "$IDS" --prefill --gen 129 2>&1 | grep '^pos' | tail -128 |
    awk '{s+=$3} END {printf "decode after 1500-token prompt: %.1f ms/token (%.1f tok/s)\n", s/NR, 1000*NR/s}'
} | tee "$OUT"
