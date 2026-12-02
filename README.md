# shifter-780m

A fast, self-contained pure-Vulkan inference engine and OpenAI-compatible server
for **Qwen3.6-35B-A3B** in [Shifter](https://github.com/yufenghuang/shifter)'s
SQ4 format ([`hif1000/Qwen3.6-35B-A3B-SQ4-GGUF`](https://huggingface.co/hif1000/Qwen3.6-35B-A3B-SQ4-GGUF))
on the **AMD Radeon 780M (gfx1103)** integrated GPU — zero ROCm or CUDA build
dependencies.

## Headline Performance (Radeon 780M, Ryzen 7 8745HS, DDR5-5600, RADV)

Same machine, same model vs. `llama.cpp` Vulkan (`llama-bench -ngl 99 -fa 1`,
unsloth `Qwen3.6-35B-A3B-UD-Q4_K_M`, 20.6 GiB). Full breakdown and accuracy
gates in [`PERFORMANCE.md`](PERFORMANCE.md).

| Workload | `llama.cpp` Vulkan (Q4_K_M) | `shifter-780m` Vulkan (SQ4) | Speedup |
|---|---:|---:|---:|
| **Prefill, 1,000 tokens** | 435 tok/s | **845 tok/s** (`1.18 s`) | **1.94×** |
| **Prefill, 4,000 tokens** | 427 tok/s | **1,025 tok/s** (`3.90 s`) | **2.40×** |
| **Prefill, 8,000 tokens** | 342 tok/s | **975 tok/s** (`8.20 s`) | **2.85×** |
| **Decode, short context (1-tok)** | 24.6 tok/s | **27.4 tok/s** (`36.4 ms`) | **1.11×** |
| **Decode, 8K context (1-tok)** | 20.1 tok/s | **25.6 tok/s** (`39.0 ms`) | **1.27×** |
| **Decode + lossless MTP (`K=3`), coding / 1K** | 24.6 tok/s | **47.4 – 54.9 tok/s** | **1.93 – 2.23×** |
| **Decode + lossless MTP (`K=3`), 8K – 10K** | 20.1 tok/s | **33.3 – 47.1 tok/s** | **1.66 – 2.34×** |

### Why it's fast
- **RDNA3 cooperative-matrix Vulkan shaders:** 256-thread `128×128` INT8 and SQ4/5/6 WMMA GEMMs with conflict-free 72-byte LDS, branchless global prefetch, compacted 1D MoE tile dispatch, and biased SWAR SQ4/5/6 decoding.
- **Chunkwise FP16 WMMA GDN & Flash Attention:** `B=32` parallel GDN recurrence with VGPR-resident FP32 state, zero-spill `BC=32` Flash Attention (`6.6 TFLOPS`), and end-to-end FP16 prefill intermediates (keeping residual `x`, conv rings, and GDN state in exact FP32).
- **Lossless MTP speculative decoding:** Uses the checkpoint's built-in `mtp.layers.0` (`blk.40`) and frequency-ranked 65K shortlist with small-batch `T=2..5` verify kernels and zero-copy GDN rollback (`1.4–2.0×` over single-token decode, bit-exact at `temperature = 0` and lossless rejection sampling at `temperature > 0`).
- **Four-tier KV + GDN prefix cache:** `live` > `active` GPU snapshots > GPU-pinned system+tools snapshots > disk-persisted caches (`~/.cache/shifter-780m/`, reloading a 10K system prompt in `~0.15 s`).

## Build and run

Requirements: a C++20 compiler, `glslc`, `libvulkan` (Mesa RADV on Linux), and Python 3 for `serve.py`.

Download [`Qwen3.6-35B-A3B-SQ4.gguf`](https://huggingface.co/hif1000/Qwen3.6-35B-A3B-SQ4-GGUF)
into `models/`, then build and serve:

```sh
make                                   # pure Vulkan: build/engine + build/spv/*.spv
uv venv .venv && uv pip install --python .venv/bin/python numpy tokenizers jinja2
.venv/bin/python serve.py --port 8000 --capacity 131072  # OpenAI-compatible API

curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is the capital of France?"}],
       "chat_template_kwargs":{"enable_thinking":false},"max_tokens":48,"temperature":0}'
```

The model loads in ~3 s (~21.0 GiB resident at 8K context, ~24.7 GiB at 128K
context with MTP enabled and 4K prefill chunks). `serve.py` enables lossless
MTP speculative decoding by default (`--spec-k 3 --mtp-vocab 65536`; pass
`--spec-k 0` to disable) and maintains the four-tier prefix cache (configurable
via `--cache-dir`). Multi-turn thinking traces are preserved by default
(`preserve_thinking=True`, disable with `--no-preserve-thinking`) so follow-up
turns reuse the live KV cache, while one-shot utility prompts (such as
OpenCode's session-naming requests) run ephemerally without clobbering the
active session. Tool calls (Qwen XML format) come back as OpenAI `tool_calls`
(with multi-turn JSON-string arguments normalized automatically); thinking text
comes back as `reasoning_content`. One request at a time.

For clients like **OpenCode** that support interleaved thinking, configure the
model entry with:

```json
"interleaved": {
  "field": "reasoning_content"
}
```

so prior `<think>` blocks are sent back on follow-up turns and hit the live KV cache.

### Direct CLI and verification gates

```sh
build/engine --model models/Qwen3.6-35B-A3B-SQ4.gguf --ids 760,6511,314,9338,369 --gen 32
```

Flags: `[--prefill] [--gen N] [--spec-k K] [--mtp-vocab V] [--capacity N] [--chunk 4096] [--layers-per-submit 4] [--timing]`.
Verification gates: `--check-decode`, `--check-mtp`, `--check-verify`, `--trace`, `--layers`, `--probe`.

Prefill defaults to `--chunk 4096` (clamped to `--capacity`) and
`--layers-per-submit 4`, keeping each GPU submission short enough to avoid the
amdgpu ring timeout while minimizing submit stalls.

### Optional HSA / SHI4 add-in

Pure Vulkan has **zero performance penalty** on the official SQ4 checkpoint.
The repo also includes experimental SHI4 / native INT4 WMMA (`v_wmma_i32_16x16x16_iu4`)
tooling documented in [`INT4.md`](INT4.md):
- `--a4` runs SHI4 three-product activations on Vulkan INT8 WMMA (works in the default build).
- `make WITH_HSA=1` and `make hip` (requiring `clang` + ROCr/ROCm) enable the experimental `--a4-hsa` path and HIP microbenchmarks (known to trigger MES resets on gfx1103).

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

## Tools

- `tools/sqref.py` — numpy float64 reference (oracle), `--mode a8` emulates
  Shifter's arithmetic. `"The capital of France is"` -> `" Paris, a city renowned for"` (greedy).
- `tools/gguf_dump.py` — header and tensor table dump.

## Acknowledgments

Huge thanks to **Yufeng Huang** ([`@yufenghuang`](https://github.com/yufenghuang) /
[`hif1000`](https://huggingface.co/hif1000)) for creating
[Shifter](https://github.com/yufenghuang/shifter), designing the SQ4/SHI
native-integer quantization format ([*Shifter Quantization: Compact Representations for Native Integer Computation*](https://arxiv.org/abs/2611.33080)),
and releasing the [`hif1000/Qwen3.6-35B-A3B-SQ4-GGUF`](https://huggingface.co/hif1000/Qwen3.6-35B-A3B-SQ4-GGUF)
checkpoint. Shifter's protected-A8 and SQ4/5/6 representation is what makes
these integer WMMA prefill speeds possible on RDNA3.

Thanks also to the Qwen team for [`Qwen/Qwen3.6-35B-A3B`](https://huggingface.co/Qwen/Qwen3.6-35B-A3B).

## License

Apache License 2.0 — see [`LICENSE`](LICENSE). Third-party `third_party/nlohmann/json.hpp` is MIT-licensed.
