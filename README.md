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
| **Prefill, 1,000 tokens** | 435 tok/s | **1,002 tok/s** (`1.00 s`) | **2.30×** |
| **Prefill, 4,000 tokens** | 427 tok/s | **1,205 tok/s** (`3.32 s`) | **2.82×** |
| **Prefill, 8,000 tokens** | 342 tok/s | **1,168 tok/s** (`6.85 s`) | **3.42×** |
| **Decode, short context (1-tok)** | 24.6 tok/s | **27.4 tok/s** (`36.4 ms`) | **1.11×** |
| **Decode, 8K context (1-tok)** | 20.1 tok/s | **25.8 tok/s** (`38.8 ms`) | **1.28×** |
| **Decode + lossless MTP (`K=3`), coding / 1K** | 24.6 tok/s | **49.7 – 54.9 tok/s** | **2.02 – 2.23×** |
| **Decode + lossless MTP (`K=3`), 8K – 10K** | 20.1 tok/s | **36.4 – 47.1 tok/s** | **1.81 – 2.34×** |

### Why it's fast
- **RDNA3 cooperative-matrix Vulkan shaders:** 256-thread `128×128` INT8 and SQ4/5/6 WMMA GEMMs with conflict-free 72-byte LDS, branchless global prefetch, compacted 1D MoE tile dispatch, coalesced 16-lane sparse outlier preload + 4-way MLP epilogues, row-local transposed `outlier_gather`, overlapped 2-segment `moe.shared.gate`, coalesced `packHalf2x16` FP16 stores, and biased SWAR SQ4/5/6 decoding.
- **Transposed Flash Attention & Chunkwise WMMA GDN:** Zero-spill 8-wave transposed `BN=64` Flash Attention (`S^T = K @ Q^T`, `O^T = V^T @ P^T` with 100% in-register online softmax, zero manual `V` transpose, `7.3–7.8 TFLOPS`), `B=32` parallel GDN recurrence with VGPR-resident FP32 state, zero-spill decode GDN kernels, and end-to-end FP16 prefill intermediates (keeping residual `x`, conv rings, and GDN state in exact FP32).
- **Lossless MTP speculative decoding:** Uses the checkpoint's built-in `mtp.layers.0` (`blk.40`) and frequency-ranked 65K shortlist with two-phase barrier-free FP16 WMMA `T=2..5` verify attention (`3–4×` faster than scalar), parallel 30-layer GDN rollback (2 barriers vs 60), and lossless cumulative-confidence adaptive draft early-exit (`ENGINE_SPEC_CONF`, `0` disables) — bit-exact at `temperature = 0` and exact rejection sampling at `temperature > 0`.
- **Sparse paged KV & four-tier prefix cache:** Vulkan sparse virtual paged KV (`VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT`) commits 22 MiB physical slabs per 1,024 tokens on demand (~21.9 GiB resident at startup even at 128K–256K virtual context), paired with a four-tier prefix cache (`live` > `active` GPU snapshots > GPU-pinned system+tools snapshots > disk-persisted caches in `~/.cache/shifter-780m/`).

## Build and run

Requirements: a C++20 compiler, `glslc`, `libvulkan` (Mesa RADV on Linux), and Python 3 for `serve.py`.

Download [`Qwen3.6-35B-A3B-SQ4.gguf`](https://huggingface.co/hif1000/Qwen3.6-35B-A3B-SQ4-GGUF)
into `models/`, then build and serve:

```sh
make                                   # pure Vulkan: build/engine + build/spv/*.spv
uv venv .venv && uv pip install --python .venv/bin/python numpy tokenizers jinja2
.venv/bin/python serve.py --port 8000  # OpenAI-compatible API (200K default capacity)

curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is the capital of France?"}],
       "enable_thinking":false,"max_tokens":48,"temperature":0}'
```

The model loads in ~2.7 s (~20.8 GiB resident at startup without MTP, ~22.1 GiB
with MTP at the default 200K (`204800`) virtual context using Vulkan sparse paged KV, committing 22 MiB
per 1,024 tokens on demand; pass `ENGINE_EAGER_KV=1` to pre-commit eagerly). `serve.py` enables lossless
MTP speculative decoding by default (`--spec-k 3 --mtp-vocab 65536`; pass
`--spec-k 0` to disable) and maintains the four-tier prefix cache (configurable
via `--cache-dir`). Multi-turn thinking traces are preserved by default
(`preserve_thinking=True`, disable with `--no-preserve-thinking`) so follow-up
turns reuse the live KV cache, while one-shot utility prompts (such as
OpenCode's session-naming requests) run ephemerally without clobbering the
active session. Tool calls (Qwen XML format) come back as OpenAI `tool_calls`
(with multi-turn JSON-string arguments normalized automatically); thinking text
comes back as `reasoning_content`. One request at a time.

### Thinking and sampling parameters

Qwen3.6-35B-A3B uses a **binary thinking toggle** (on by default; no separate low/medium/high thinking levels in the model's chat template). On `POST /v1/chat/completions`, thinking and sampling can be controlled per request:

- **Thinking on/off** (precedence order):
  1. `chat_template_kwargs.enable_thinking` (`true` / `false`)
  2. Top-level `enable_thinking` (`true` / `false`)
  3. OpenAI-style `reasoning_effort` (top-level, `chat_template_kwargs.reasoning_effort`, or `reasoning.effort`): `"none"` / `"off"` / `"disabled"` disables thinking; `"minimal"` / `"low"` / `"medium"` / `"high"` / `"xhigh"` / `"max"` enables it
  4. Ephemeral background utility requests (e.g. session titling) automatically default to `enable_thinking: false` unless explicitly overridden
  5. `--no-thinking` CLI flag on `serve.py` defaults thinking off server-wide when omitted by the request
- **Multi-turn thinking preservation:** `preserve_thinking` (top-level or in `chat_template_kwargs`, defaults to `true`; disable globally with `--no-preserve-thinking`).
- **Sampling parameters** (supported on `/v1/chat/completions` and `/v1/completions`, all lossless with MTP speculative decoding):
  - `temperature` (default `0.6`, `<= 0` for greedy), `top_p` (default `0.95`), `top_k` (default `20`), `min_p` (default `0.0`), `presence_penalty` (default `0.0`), `repetition_penalty` (default `1.0`, applied over generated tokens), and `seed`.

Recommended Qwen3.6-35B-A3B presets from Hugging Face:

| Preset | Thinking | `temperature` | `top_p` | `top_k` | `min_p` | `presence_penalty` | `repetition_penalty` |
|---|---|---:|---:|---:|---:|---:|---:|
| **Precise coding** (default) | on | `0.6` | `0.95` | `20` | `0.0` | `0.0` | `1.0` |
| **General reasoning** | on | `1.0` | `0.95` | `20` | `0.0` | `1.5` | `1.0` |
| **Non-thinking / instruct** | off (`enable_thinking: false`) | `0.7` | `0.8` | `20` | `0.0` | `1.5` | `1.0` |

### OpenCode configuration

For **OpenCode** (v2.4+), put sampling parameters and `enable_thinking` under `"body"` (not `"settings"`, which `@ai-sdk/openai-compatible` drops from the HTTP payload) and set `"compatibility": {"reasoningField": "reasoning_content"}` so prior `<think>` blocks are sent back on follow-up turns and hit the live KV cache. Example `~/.config/opencode/opencode.json` with switchable presets (`#coding`, `#general`, `#no-thinking`):

```json
{
  "$schema": "https://opencode.ai/config.json",
  "providers": {
    "shifter": {
      "package": "@ai-sdk/openai-compatible",
      "name": "shifter-780m",
      "settings": {
        "baseURL": "http://127.0.0.1:8000/v1",
        "apiKey": "local"
      },
      "models": {
        "qwen3.6-35b-a3b-sq4": {
          "name": "Qwen3.6-35B-A3B SQ4 (780M)",
          "compatibility": {
            "reasoningField": "reasoning_content"
          },
          "limit": {
            "context": 204800,
            "output": 16384
          },
          "body": {
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 20,
            "min_p": 0.0,
            "presence_penalty": 0.0,
            "repetition_penalty": 1.0
          },
          "variants": [
            {
              "id": "coding",
              "body": {
                "temperature": 0.6,
                "top_p": 0.95,
                "top_k": 20,
                "min_p": 0.0,
                "presence_penalty": 0.0,
                "repetition_penalty": 1.0
              }
            },
            {
              "id": "general",
              "body": {
                "temperature": 1.0,
                "top_p": 0.95,
                "top_k": 20,
                "min_p": 0.0,
                "presence_penalty": 1.5,
                "repetition_penalty": 1.0
              }
            },
            {
              "id": "no-thinking",
              "body": {
                "enable_thinking": false,
                "temperature": 0.7,
                "top_p": 0.8,
                "top_k": 20,
                "min_p": 0.0,
                "presence_penalty": 1.5,
                "repetition_penalty": 1.0
              }
            }
          ]
        }
      }
    }
  }
}
```

### Direct CLI and verification gates

```sh
build/engine --model models/Qwen3.6-35B-A3B-SQ4.gguf --ids 760,6511,314,9338,369 --gen 32
```

Flags: `[--prefill] [--gen N] [--spec-k K] [--mtp-vocab V] [--capacity N] [--chunk 4096] [--layers-per-submit 2] [--timing]`.
Verification gates: `--check-decode`, `--check-mtp`, `--check-verify`, `--trace`, `--layers`, `--probe`.

By default the engine runs on a dedicated **async-compute** Vulkan queue at **`VK_QUEUE_GLOBAL_PRIORITY_LOW_KHR`** (off the compositor's GFX ring, so the desktop stays responsive during prefill and decode; override with `ENGINE_GPU_QUEUE=gfx` or `ENGINE_GPU_PRIORITY=medium`). Prefill defaults to `--chunk 4096` (clamped to `--capacity`) and `--layers-per-submit 2`, keeping each GPU submission short without hurting throughput.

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

Thanks also to the Qwen team for [`Qwen/Qwen3.6-35B-A3B`](https://huggingface.co/Qwen/Qwen3.6-35B-A3B), and to **Ashley Hart** ([`ashhart/TensorFold`](https://github.com/ashhart/TensorFold), `vulkan_tf`) for inspiring the RDNA3 transposed register-softmax FlashAttention layout, `VK_KHR_pipeline_executable_properties` spill inspection, and Vulkan sparse virtual paged KV approach.

## License

Apache License 2.0 — see [`LICENSE`](LICENSE). Third-party `third_party/nlohmann/json.hpp` is MIT-licensed.
