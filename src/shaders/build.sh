#!/bin/sh
# Compile every compute shader to SPIR-V: build.sh OUTDIR
set -e
out=${1:?output directory}
mkdir -p "$out"
here=$(dirname "$0")
for f in "$here"/*.comp; do
  glslc --target-env=vulkan1.3 -O -I"$here" "$f" -o "$out/$(basename "$f" .comp).spv"
done
