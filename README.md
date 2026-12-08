# shifter-780m

A fast, self-contained **pure-Vulkan** LLM + vision engine and OpenAI-compatible server built specifically for **Linux on AMD Zen 4 APUs (Radeon 780M / `gfx1103`, Mesa RADV)** — zero ROCm, HIP, or CUDA dependencies to build or run.

Headlined by **[Qwen4-35B-A3B](https://huggingface.co/chrisjaustin/Qwen4-35B-A3B-SHI4-GGUF)** (text + vision + SSD n-gram engram + built-in speculative decoding), alongside **[Inkling-2-Mini](https://huggingface.co/chrisjaustin/Inkling-2-Mini-SHI4-GGUF)** and **[Qwen3.6-35B-A3B](https://huggingface.co/hif1000/Qwen3.6-35B-A3B-SQ4-GGUF)**. Ready-to-run GGUF weights are on Hugging Face:

- **Qwen4-35B-A3B (`SHI4 + SQ6 head`, text + vision):** [`chrisjaustin/Qwen4-35B-A3B-SHI4-GGUF`](https://huggingface.co/chrisjaustin/Qwen4-35B-A3B-SHI4-GGUF) *(paired with engram + [`mmproj-F16.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF))*
- **Qwen4-35B-A3B (`EXL3`, direct safetensors):** [`turboderp/Qwen4-35B-A3B-exl3`](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3) *(native pure-Vulkan `mul1` trellis engine for `4.17bpw_h5_ng8` and `3.17bpw_h4_ng8`)*
- **Inkling-2-Mini (`SHI4 + DSpark`):** [`chrisjaustin/Inkling-2-Mini-SHI4-GGUF`](https://huggingface.co/chrisjaustin/Inkling-2-Mini-SHI4-GGUF)
- **Qwen3.6-35B-A3B (`SQ4 + MTP`):** [`hif1000/Qwen3.6-35B-A3B-SQ4-GGUF`](https://huggingface.co/hif1000/Qwen3.6-35B-A3B-SQ4-GGUF)

> [!NOTE]
> The [`chrisjaustin/Qwen4-35B-A3B-SHI4-GGUF`](https://huggingface.co/chrisjaustin/Qwen4-35B-A3B-SHI4-GGUF) and [`chrisjaustin/Inkling-2-Mini-SHI4-GGUF`](https://huggingface.co/chrisjaustin/Inkling-2-Mini-SHI4-GGUF) checkpoints use Shifter's RDNA3-native integer packing (`SHI4` / `SQ6` / `int8-channel`) and run with **`shifter-780m`** rather than mainline `llama.cpp`.

---

## Why run this on a Zen 4 / Radeon 780M?

Zen 4 laptops and mini-PCs with a Radeon 780M iGPU and unified DDR5 memory can comfortably hold 35B MoE models, but generic Vulkan backends leave huge prompt-processing speed on the table when reading large codebases or multi-turn chats.

`shifter-780m` combines **Shifter integer quantization** and **native EXL3 trellis quantization** with hand-tuned **RDNA3 cooperative-matrix Vulkan shaders** (including FA3/FA4-style pipelined transposed FlashAttention, LPT causal scheduling, bank-conflict-free in-register `V` transposes, token-major fused H512/H128+MoE quantization, WMMA GDN block inversion, and WMMA ViT FlashAttention), reaching **1,005–1,026 tok/s prefill on Qwen4** and **1,205 tok/s prefill on Qwen3.6** (`2.8–3.4×` faster than `llama.cpp` Vulkan on the exact same machine), plus lossless speculative decoding for **33–55 tok/s generation**:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/prefill-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/charts/prefill-light.svg">
  <img alt="Prompt prefill throughput on Radeon 780M: Qwen3.6 vs llama.cpp Vulkan and Qwen4 EXL3 vs SHI4" src="docs/charts/prefill-light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/decode-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/charts/decode-light.svg">
  <img alt="Decode and speculative generation throughput on Radeon 780M across Qwen4, Qwen3.6, and Inkling-2-Mini" src="docs/charts/decode-light.svg">
</picture>

| Model | Hugging Face Repo | Prefill (`4K–8K`) | Decode (1-tok) | Decode (Speculative) | Memory | Details |
|---|---|---:|---:|---:|---|---|
| **Qwen4-35B-A3B (`EXL3 4.17bpw`)** *(Text + Vision)* | [`turboderp/Qwen4-35B-A3B-exl3`](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3) | **995–1,021 tok/s** *(warm)* | **24.1–24.2 tok/s** | **43.6–47.1 tok/s** *(MTP `K=3`, 1K–4K)* | `~20.9 GiB` + `889 MB` ViT | [`docs/qwen4.md`](docs/qwen4.md) |
| **Qwen4-35B-A3B (`SHI4`)** *(Text + Vision)* | [`chrisjaustin/Qwen4-35B-A3B-SHI4-GGUF`](https://huggingface.co/chrisjaustin/Qwen4-35B-A3B-SHI4-GGUF) | **1,017–1,026 tok/s** *(warm)* / **807 tok/s** *(cold)* | **22.1–22.5 tok/s** | **39.3–40.4 tok/s** *(MTP `K=3`, 1K–4K)* | `~22.9 GiB` + `889 MB` ViT | [`docs/qwen4.md`](docs/qwen4.md) |
| **Inkling-2-Mini** *(Looped MoE + DSpark)* | [`chrisjaustin/Inkling-2-Mini-SHI4-GGUF`](https://huggingface.co/chrisjaustin/Inkling-2-Mini-SHI4-GGUF) | **702–715 tok/s** | **18.9 tok/s** | **41.7 tok/s** *(coding, `DSpark K=7`)* | `16.70 GiB` + `406 MiB` | [`docs/inkling2.md`](docs/inkling2.md) |
| **Qwen3.6-35B-A3B** *(Fastest Baseline)* | [`hif1000/Qwen3.6-35B-A3B-SQ4-GGUF`](https://huggingface.co/hif1000/Qwen3.6-35B-A3B-SQ4-GGUF) | **1,168–1,205 tok/s** *(`2.8–3.4× llama.cpp`)* | **27.4 tok/s** | **49.7–54.9 tok/s** *(coding, MTP `K=3`)* | `~21.8 GiB` | [`docs/qwen36.md`](docs/qwen36.md) |

*Measured on an AMD Ryzen 7 8745HS (Zen 4 / Radeon 780M, DDR5-5600, Mesa RADV). See [`PERFORMANCE.md`](PERFORMANCE.md) for full `llama.cpp` Vulkan comparisons.*

---

## Quick Start

### 1. Prerequisites and build

You need a Linux system with Mesa RADV (`libvulkan`), a C++20 compiler (`g++`), `glslc` (from `shaderc`), and Python 3 (with [`uv`](https://docs.astral.sh/uv/) or `pip`).

- **Memory:** ~32 GiB+ system RAM / UMA aperture is recommended for Qwen4 or Qwen3.6 (`~22–23 GiB` resident, plus `21.76 GB` fast NVMe SSD space for Qwen4's engram table). Systems with 24 GiB RAM can run [`chrisjaustin/Inkling-2-Mini-SHI4-GGUF`](https://huggingface.co/chrisjaustin/Inkling-2-Mini-SHI4-GGUF) (`~17 GiB`).

```sh
git clone https://github.com/busterwood/shifter-780m.git
cd shifter-780m

make -j$(nproc)                                   # builds build/engine + SPIR-V shaders
uv venv .venv && uv pip install --python .venv/bin/python \
  numpy tokenizers jinja2 pillow huggingface_hub
```

### 2. Download a model from Hugging Face

#### Option A: Qwen4-35B-A3B (Headline — Text + Vision + SSD Engram)

Download the main quantized checkpoint from [`chrisjaustin/Qwen4-35B-A3B-SHI4-GGUF`](https://huggingface.co/chrisjaustin/Qwen4-35B-A3B-SHI4-GGUF), plus the companion SSD engram table (`Q8_0`, `21.76 GB`) and optional vision projector (`mmproj-F16.gguf`, `899 MB`) from [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF):

```sh
# 1. Core Qwen4-35B-A3B SHI4 checkpoint (~20.1 GiB)
.venv/bin/hf download chrisjaustin/Qwen4-35B-A3B-SHI4-GGUF \
  Qwen4-35B-A3B-SHI4.gguf --local-dir models/qwen4

# 2. External SSD engram (PLE) n-gram table (~21.8 GB)
.venv/bin/hf download unsloth/Qwen4-35B-A3B-GGUF \
  engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file --local-dir models/qwen4
mv models/qwen4/engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file models/qwen4/

# 3. Optional: Vision encoder for image inputs (~899 MB, auto-detected if present)
.venv/bin/hf download unsloth/Qwen4-35B-A3B-GGUF \
  mmproj-F16.gguf --local-dir models/qwen4
```

Or run **EXL3 safetensors directly** (faster decode, ~1.5 GiB smaller VRAM footprint, zero conversion step — reuses the same companion engram & `mmproj-F16.gguf` in `models/qwen4/`):

```sh
.venv/bin/hf download turboderp/Qwen4-35B-A3B-exl3 \
  --revision 4.17bpw_h5_ng8 --local-dir models/qwen4-exl3-4.17bpw
.venv/bin/python serve.py --model models/qwen4-exl3-4.17bpw
# or equivalently: ./scripts/serve-qwen4-exl3.sh
```

*(Upstream model card: [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B). Technical details: [`docs/qwen4.md`](docs/qwen4.md).)*

#### Option B: Inkling-2-Mini (Smaller footprint + DSpark drafter)

Download both files from [`chrisjaustin/Inkling-2-Mini-SHI4-GGUF`](https://huggingface.co/chrisjaustin/Inkling-2-Mini-SHI4-GGUF):

```sh
.venv/bin/hf download chrisjaustin/Inkling-2-Mini-SHI4-GGUF \
  Inkling-2-Mini-SHI4.gguf Inkling-2-Mini-DSpark.gguf --local-dir models/inkling2
```

*(Upstream models: [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) and [`intuit/Inkling-2-Mini-dspark`](https://huggingface.co/intuit/Inkling-2-Mini-dspark). Technical details: [`docs/inkling2.md`](docs/inkling2.md).)*

#### Option C: Qwen3.6-35B-A3B (Fastest dense-residual coding baseline)

Download from [`hif1000/Qwen3.6-35B-A3B-SQ4-GGUF`](https://huggingface.co/hif1000/Qwen3.6-35B-A3B-SQ4-GGUF):

```sh
.venv/bin/hf download hif1000/Qwen3.6-35B-A3B-SQ4-GGUF \
  Qwen3.6-35B-A3B-SQ4.gguf --local-dir models
```

*(Upstream model: [`Qwen/Qwen3.6-35B-A3B`](https://huggingface.co/Qwen/Qwen3.6-35B-A3B). Technical details: [`docs/qwen36.md`](docs/qwen36.md).)*

### 3. Start the OpenAI-compatible server

Use the launcher script for your model (serves on `http://127.0.0.1:8000/v1`, auto-detecting the Qwen4 engram and `mmproj-F16.gguf`):

```sh
./scripts/serve-qwen4.sh     # Qwen4-35B-A3B (text + vision + engram + MTP)
# or:
./scripts/serve-qwen4-exl3.sh  # Qwen4-35B-A3B EXL3 4.17bpw safetensors (text + vision + MTP)
./scripts/serve-inkling.sh   # Inkling-2-Mini (SHI4 + DSpark K=7)
./scripts/serve-qwen36.sh    # Qwen3.6-35B-A3B (SQ4 + MTP)
```

Test text chat with `curl`:

```sh
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "messages": [{"role": "user", "content": "Explain why unified memory helps local MoE inference in 2 sentences."}],
    "enable_thinking": false,
    "max_tokens": 128,
    "temperature": 0
  }'
```

And if you downloaded `mmproj-F16.gguf` for **Qwen4**, send images via standard OpenAI `image_url` parts (`data:image/...;base64,...`, `http(s)://`, or local `file://` URLs on loopback):

```sh
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "messages": [{
      "role": "user",
      "content": [
        {"type": "text", "text": "What is in this screenshot?"},
        {"type": "image_url", "image_url": {"url": "file:///path/to/image.png"}}
      ]
    }],
    "enable_thinking": false,
    "max_tokens": 256
  }'
```

---

## Everyday Server Highlights

- **Zero-config auto-detection:** `serve.py` picks the right architecture, tokenizer, chat template, tool-call parser, speculative drafter defaults (`--spec-k 3` for Qwen4/Qwen3.6, `--spec-k 7` for Inkling + DSpark), and companion `mmproj-F16.gguf` / engram files automatically.
- **Responsive desktop while generating:** Runs on a dedicated low-priority Vulkan async-compute queue (`VK_QUEUE_GLOBAL_PRIORITY_LOW_KHR`), keeping your compositor smooth even during 4,000-token prefills.
- **Instant multi-turn reuse (4-tier KV prefix cache):** Reuses live GPU state, GPU snapshots, pinned system prompts, and disk caches (`~/.cache/shifter-780m/`), including collision-free `(image_token_id, sha256)` prefix matching across Qwen4 image turns.
- **Prefill progress heartbeats:** Streaming `/v1/chat/completions` emits an OpenAI-compatible `"prefill"` progress chunk roughly every `0.5` seconds during long prefills (`done`, `total`, `tok_s`, `eta_s`), so coding agents know prefill progress and don't time out waiting for the first token.
- **Sparse paged 200K virtual context:** Allocates KV physical memory only as your conversation grows (`--capacity 204800` default).

---

## Documentation

- **Per-model technical details:**
  - **[`docs/qwen4.md`](docs/qwen4.md)** — Qwen4-35B-A3B (`qwen4exp`) architecture, SSD engram, F16 ViT + 3D MRoPE, benchmarks, and tools ([HF](https://huggingface.co/chrisjaustin/Qwen4-35B-A3B-SHI4-GGUF)).
  - **[`docs/inkling2.md`](docs/inkling2.md)** — Inkling-2-Mini + DSpark (`inkling2_loop`) architecture, drafter breakdowns, benchmarks, and tools ([HF](https://huggingface.co/chrisjaustin/Inkling-2-Mini-SHI4-GGUF)).
  - **[`docs/qwen36.md`](docs/qwen36.md)** — Qwen3.6-35B-A3B (`qwen35`) benchmarks vs. `llama.cpp`, MTP verifier breakdown, and checkpoint spec ([HF](https://huggingface.co/hif1000/Qwen3.6-35B-A3B-SQ4-GGUF)).
- **Serving & internals:**
  - **[`SERVING.md`](SERVING.md)** — Full `serve.py` & `build/engine` CLI flags, thinking/sampling parameters, Qwen4 image API details, OpenAI SSE `"prefill"` extension schema, and OpenCode (`opencode.json`) configuration.
  - **[`PERFORMANCE.md`](PERFORMANCE.md)** — Detailed benchmarks against `llama.cpp` Vulkan, kernel timings, and accuracy gates.
  - **[`ARCHITECTURE.md`](ARCHITECTURE.md)** — Shared RDNA3 pure-Vulkan shader design, sparse paged KV, and optional HSA add-in.
  - **[`INT4.md`](INT4.md)** — Experimental native INT4 WMMA (`v_wmma_i32_16x16x16_iu4`) HIP/HSA path and quantization ablations.

---

## Acknowledgments & License

Built on the shoulders of:

- **Yufeng Huang** ([`@yufenghuang`](https://github.com/yufenghuang) / [`hif1000`](https://huggingface.co/hif1000)) for [Shifter](https://github.com/yufenghuang/shifter), the SQ4/SHI native-integer quantization format ([arXiv:2611.33080](https://arxiv.org/abs/2611.33080)), and [`hif1000/Qwen3.6-35B-A3B-SQ4-GGUF`](https://huggingface.co/hif1000/Qwen3.6-35B-A3B-SQ4-GGUF).
- **turboderp** ([`turboderp-org/exllamav3`](https://github.com/turboderp-org/exllamav3)) for EXL3 trellis quantization (`mul1` codebook) and [`turboderp/Qwen4-35B-A3B-exl3`](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3).
- **Qwen Team** for [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) and [`Qwen/Qwen3.6-35B-A3B`](https://huggingface.co/Qwen/Qwen3.6-35B-A3B).
- **Thinking Machines Lab** & **Intuit** for [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) and [`intuit/Inkling-2-Mini-dspark`](https://huggingface.co/intuit/Inkling-2-Mini-dspark).
- **Unsloth** for the Qwen4 engram & `mmproj-F16.gguf` companion weights in [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) and [`unsloth/Inkling-2-Mini-GGUF`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF).
- **Ashley Hart** ([`ashhart/TensorFold`](https://github.com/ashhart/TensorFold)) for RDNA3 transposed register-softmax FlashAttention and Vulkan sparse virtual paged KV inspiration.

Apache License 2.0 — see [`LICENSE`](LICENSE). Third-party `third_party/nlohmann/json.hpp` is MIT-licensed.
