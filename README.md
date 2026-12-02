# shifter-780m

Qwen3.6-35B-A3B in Shifter's SQ4 format (`hif1000/Qwen3.6-35B-A3B-SQ4-GGUF`)
on the Radeon 780M (gfx1103) through Vulkan. Shifter itself
(`~/Work/shifter`, paper `2611.33080v2.pdf`) is CUDA-only and is used here as
a read-only reference; nothing links against it.

## The checkpoint (what the reader must honour)

- Profile `qwen35-mapped-sq`, execution profile `protected-a8`. The embedded
  JSON `shifter.model_map` lists every weight's codec, logical slices
  (`parameters`), input-scale segments and rotation.
- **The map's `storage` offsets are not the file's.** The GGUF tensor table is
  authoritative; the 82 expert stacks are renamed
  `blk.N.ffn_{gate_up,down}_exps.weight` (MTP layer = `blk.40`). All 1138
  tensors match their stored SHA-256 under that mapping.
- Routed experts: gate+up `sq4-g8-a1s1` (4.25 bpw), down `sq5-g8-a1s1`
  (5.25 bpw), both behind a signed 512-wide Hadamard rotation. Output head
  `sq6-g8-a1s1` with H512. Attention, GDN, shared expert and embedding are
  INT8 per output channel with BF16 input/output channel scales. Router and
  GDN a/b projections are BF16.
- SQ block: 32 weights = 4*bits bytes of signed codes (LSB-first bitstream)
  + one byte of four 2-bit group states. Operand = `(2q + (s&1)) << (s>>1)`,
  always within INT8.
- Weight = `scale_out[row] * P[row,k] * scale_in[seg][k]` in the rotated basis:
  inputs get signs, the normalized H512 butterfly, then `scale_in`.
- A8 activations (Shifter `channel_quant.cuh`): per vector, threshold
  6*RMS; values above it (at most 32, doubling the threshold until so) stay
  FP32 and are added exactly; the rest are INT8 with scale peak/127.
- Norms: layer, q/k and final RMSNorm weights are zero-centred (`w + 1`); the
  GDN gated norm is plain. GDN value head h uses key head h // 2. Conv taps
  are `[tap][channel]`, tap 3 = current token.

## Build and run

```sh
make                                   # build/engine + build/spv/*.spv (glslc, libvulkan)
uv venv .venv && uv pip install --python .venv/bin/python numpy tokenizers jinja2
.venv/bin/python serve.py --port 8000 --capacity 32768   # OpenAI-compatible API
curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is the capital of France?"}],
       "chat_template_kwargs":{"enable_thinking":false},"max_tokens":48,"temperature":0}'
```

The model loads in ~3 s (~21.0 GiB resident at 8K context, ~24.7 GiB at 128K
context with MTP enabled and 4K prefill chunks). `serve.py` enables lossless
MTP speculative decoding by default (`--spec-k 3 --mtp-vocab 65536`; pass
`--spec-k 0` to disable) and maintains a four-tier prefix cache (`live` >
`active` state snapshots > GPU-pinned system+tools KV+GDN snapshots >
disk-persisted caches in `~/.cache/shifter-780m/`, configurable via
`--cache-dir`). Multi-turn thinking traces are preserved by default
(`preserve_thinking=True`, disable with `--no-preserve-thinking`) so follow-up
turns reuse the live KV cache, while one-shot utility prompts (such as
OpenCode's session-naming requests) run ephemerally without clobbering the
active session. Tool calls (Qwen XML format) come back as OpenAI `tool_calls`
(with multi-turn JSON-string arguments normalized automatically); thinking text
as `reasoning_content`. One request at a time.

`build/engine --model M --ids 1,2,3 [--prefill] [--gen N] [--spec-k K]
[--mtp-vocab V] [--timing]` runs token IDs directly; `--check-decode`,
`--check-mtp`, `--check-verify`, `--trace`, `--layers`, `--probe` are the
verification and debugging gates.

Prefill defaults to `--chunk 4096` (clamped to `--capacity`) and
`--layers-per-submit 4`, keeping each GPU submission short enough to avoid the
amdgpu ring timeout while minimizing submit stalls.

See `PERFORMANCE.md` for numbers against llama.cpp on this machine, and
`INT4.md` for the SHI4 / native INT4 WMMA work (SHI4 checkpoints made from the
BF16 model, quality and speed results, and the HSA stability problem).

`--a4` prefills SHI4 projections with Shifter's A4 three-product activations
(exact, evaluated with INT8 WMMA on Vulkan); `--a4-hsa` runs them on native
INT4 WMMA through ROCr and is experimental (GPU resets on this machine).

## Tools

- `tools/sqref.py` — numpy float64 reference (oracle), `--mode a8` emulates
  Shifter's arithmetic. "The capital of France is" -> " Paris, a city
  renowned for" (greedy).
- `tools/gguf_dump.py` — header and tensor table dump.

Python tools run in `.venv` (`uv venv .venv; uv pip install numpy tokenizers jinja2`).
