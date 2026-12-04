# shifter-780m

A fast, self-contained pure-Vulkan inference engine and OpenAI-compatible server
on the **AMD Radeon 780M (gfx1103)** integrated GPU — zero ROCm or CUDA build
dependencies. Supports three model architectures through one unified binary and server
(listed most-recently-added first):

1. **Qwen4-35B-A3B (SHI4 + SQ6 head + SSD PLE + built-in MTP + vision)** — 4-stream Hyper-Connections, GDN-sigmoid + QSA Lightning Indexer block-sparse attention (`O(1)` KV beyond 2K), SSD-backed `Q8_0` n-gram engram table, and F16 ViT + 3D interleaved MRoPE image input (`--mmproj`)
2. **Inkling-2-Mini (SHI4 + DSpark drafter)** — looped-MoE (`24` physical / `48` virtual layers) + `DSpark` 3-layer block/Markov drafter
3. **Qwen3.6-35B-A3B (SQ4 + built-in MTP)** — [`hif1000/Qwen3.6-35B-A3B-SQ4-GGUF`](https://huggingface.co/hif1000/Qwen3.6-35B-A3B-SQ4-GGUF)

---

## Model Choice

| | Qwen4-35B-A3B (SHI4) | Inkling-2-Mini (SHI4 + DSpark) | Qwen3.6-35B-A3B (SQ4) |
|---|---|---|---|
| **Architecture** | `40`-layer hybrid GDN-sigmoid + QSA sparse attn + 4-stream Hyper-Connections + Layer-1 PLE n-gram table | Looped MoE (`24` physical / `48` virtual layers) + `situ` + sparse conv + DFlare | Hybrid GDN linear-attn + GQA MoE (`40` layers) |
| **Target format** | SHI4 (`4.5 bpw`) routed experts + SQ6 head + INT8 dense (`~22.4 GiB` resident @ 65K MTP) + `21.8 GB` SSD Q8_0 engram | SHI4 (`4.5 bpw`) dense/MoE (`~16.70 GiB` resident) | SQ4/SQ5/SQ6 routed experts + INT8 dense (`~21.77 GiB` resident @ 65K MTP) |
| **Drafter** | Built-in `mtp.layers.0` QSA/HC (`--spec-k 3`, `--mtp-vocab 65536` packed shortlist) | Separate `DSpark` (`--draft`, `405.5 MiB` GGUF, `96 MiB` KV, `--spec-k 7`, full `200,058` vocab) | Built-in `mtp.layers.0` (`--spec-k 3`, `--mtp-vocab 65536` packed shortlist) |
| **Context / KV** | Sparse paged Vulkan KV + QSA raw/pooled indexer cache (`O(1)` top-512 sparse attn past `pos=2051`) | Sparse paged Vulkan KV (`204,800` default virtual capacity, `192+12 MiB` physical per 1K tokens) | Sparse paged Vulkan KV (`204,800` default virtual capacity) |
| **Thinking control** | Binary on/off (`enable_thinking`) | Continuous `reasoning_effort` (`0.0–0.99` + named presets + hard-off when no tools) | Binary on/off (`enable_thinking`) |
| **Best suited for** | Long-context `O(1)` QSA sparse attention + Hyper-Connections + SSD n-gram memory | Smaller footprint (`~17 GiB`), high-accept greedy/code drafting (`up to 6.38 tok/round`) | Fastest dense-residual baseline across general coding, long context (`100K+`), and OpenCode agents |

---

## Performance: Qwen4-35B-A3B (SHI4 + SQ6 Head + SSD PLE + Built-in MTP)

Measured on the same **Radeon 780M (Ryzen 7 8745HS, DDR5-5600, RADV)** with `Qwen4-35B-A3B-SHI4-SQ6Head.gguf` (`~22.4 GiB` resident with 65K MTP) and SSD-backed `Qwen4-35B-A3B-engram-Q8_0.gguf_file` (`21.76 GB`, `160M` rows):

| Workload | Cold-engram (evicted NVMe) | Warm-engram | Notes |
|---|---:|---:|---|
| **Prefill, 1,000 tokens** | 600–651 tok/s (`1.54–1.67 s`) | **760 tok/s** (`1.32 s`) | Dense WMMA FA (`pos < 2051`) |
| **Prefill, 4,000 tokens** | **799–808 tok/s** (`4.95–5.01 s`) | **935–949 tok/s** (`4.22–4.28 s`) | Grouped masked WMMA QSA + async PLE prefetch |
| **Prefill, 8,000 tokens** | **807 tok/s** (`9.91 s`) | **940 tok/s** (`8.52 s`) | Linear scaling past `2K` via top-512 QSA |
| **Decode, 1.5K / 4K / 8K (1-tok)** | — | **22.1–22.5 tok/s** (`42.3–43.5 ms`) | `0.42–0.57 ms` wall-vs-GPU gap via Layer-0 PLE overlap |
| **Decode + lossless MTP (`K=3`), `4K` (`ids4000`)** | — | **34.1 tok/s** (`2.52 tok/rnd`, 66.7% accept) | `--mtp-vocab 65536`, `2.80 ms/draft` wall (`84.4%` step-1) |
| **Decode + lossless MTP (`K=3`), `1.5K / 8K` (WikiText-2)** | — | **25.1–26.3 / 25.7 tok/s** | `1.43–1.57 tok/rnd` |

- **Why Qwen4 differs from Qwen3.6 (0 register spills across all 113 RADV pipelines):**
  - **1-token decode (`42.5 ms` GPU vs Qwen3.6 `36.4–37.4 ms`):** `95%` of the GPU delta (`+5.20 ms`) comes directly from Qwen4's **4-stream Hyper-Connections** (`338.4 MB` of active INT8 HC weights per token across 40 layers, `4.34 ms` DRAM floor at `78 GB/s`). QSA sparse attention (`1.10 ms`) is already faster than Qwen3.6 dense GQA (`1.45 ms`) at `4K`, and Layer-0 async Vulkan submit overlap + a persistent 16-thread PLE pool hides the SSD n-gram lookup (`0.42–0.57 ms` wall-vs-GPU gap, lower than Qwen3.6's `0.95 ms`).
  - **4K prefill (`4179–4273 ms` GPU vs Qwen3.6 `3412 ms`):** Driven by the 4-stream HC residual/mix traffic (`hc.attn 273.8 ms`, `hc.ffn 478.0 ms`, `combine 275.1 ms`, with `q4_hc_combine` hitting `98%` of DRAM peak and `q4_hc_up_mix_gemm` using coalesced `wu` outliers + `SW=16` L2 swizzle), partially offset by faster GDN/router/attention projections (`-192 ms` vs Qwen3.6).
- **MTP & verification:** Packed `SQ6` 65K shortlist drafts in **`2.80 ms` wall** (`6.67 ms` full vocab) with overlapped PLE prefetch during drafting; `T=2..5` grouped-union WMMA QSA verify runs in **`58.7–71.1 ms`** (`100%` `argmax` match, `2.7–3.6 ms` rollback).

---

## Performance: Inkling-2-Mini (SHI4 + DSpark)

Measured on the same **Radeon 780M (Ryzen 7 8745HS, DDR5-5600, RADV)** with `Inkling-2-Mini-SHI4.gguf` (`16.70 GiB` resident) and full-vocab `Inkling-2-Mini-DSpark.gguf` (`405.5 MiB`, adaptive `K=7` confidence gating):

| Workload | Baseline (1-tok decode) | With DSpark (`K=7`, full vocab) | Speedup |
|---|---:|---:|---:|
| **Prefill, 4,000 tokens** | **707 – 715 tok/s** (`5.60 – 5.66 s`) | **702.1 tok/s** (`5.70 s`) | — |
| **Code (`255 tokens`, short ctx)** | 18.9 tok/s (`52.9 ms/tok`) | **41.7 tok/s** (`6.38 tok/rnd`, 78.5% accept) | **2.21×** |
| **Math (`255 tokens`, short ctx)** | — | **34.2 tok/s** (`4.55 tok/rnd`, 58.5% accept) | **1.81×** |
| **Prose (`255 tokens`, short ctx)** | 18.9 tok/s (`53.0 ms/tok`) | **21.2 tok/s** (`2.30 tok/rnd`, 38.2% accept) | **1.12×** |
| **Long context (`pos=4000`, `255 tokens`)** | 17.6 tok/s (`56.8 ms/tok`) | **21.2 tok/s** (`2.71 tok/rnd`, 43.9% accept) | **1.20×** |

- **Prefill optimizations (`619.6 → 707–715 tok/s`, `-868 ms` GPU on 4K):** Single-pass register-cached `inkling_mix.comp` (`576`-thread `H/4` fast path with fused RMSNorm), deduplicated parallel `attn.in` projections, K-clip / V-RMSNorm fused directly into `inkling_sconv_b.comp` (`attn.prep`: `146 → 96.7 ms`), end-to-end FP16 prefill handoffs (`mix`, `ctrl`, `rmsnorm`, `attn.in/out`, `moe_sum`, `sconv`, `h128_rot`, keeping residual `x` and conv rings FP32), and Split-K FlashAttention (`inkling_attn_fa.comp` + `inkling_attn_fa_merge.comp`, `-133 ms` `attn.core` on `--chunk 32` incremental prefill).
- **DSpark block drafter breakdown (`--check-mtp --timing`, full 7 steps forced):** **`15.49 ms` GPU** at `pos=4000` (down from `15.96–16.02 ms`):
  - `head.base` (`200,058 × 2,304` `gemv_i8_b_tile`): `5.80–5.81 ms` (`~79.3 GB/s` DRAM peak)
  - `markov.fold` (`7 × 200,058 × 256` `dspark_fold_argmax`, 8-lane / 16-row LDS-cached `X`): **`4.81 ms`** (`markov.argmax`: **`0.15 ms`**) when all `7` steps run; steps `s = 1..6` are skipped on GPU via `vkCmdDispatchIndirect` when `confidence_width` exits early, and `s >= 3` skip `tanh`/Pass-2 softmax when logits are not requested
  - `blk.attn` (two-phase barrier-free FP16 WMMA `dspark_attn.comp`): **`0.035 ms`** (`pos=49`) / **`0.407 ms`** (`pos=4000`, down from `1.089 ms` scalar)
  - `markov.ctx` (batched `gemv_bf16_b`): **`0.108–0.111 ms`** (down from `0.624 ms`)
  - Target verify (`T=2..8` `gemv_shi4_b.comp` + two-phase split-K WMMA `inkling_attn_b.comp` + batched `inkling_ctrl_apply` + `gemv_f32_b` router): `T=4` verify dropped `106.1 → 90.8–94.7 ms` (`attn.core` `16.82 → 5.37–5.54 ms`, `3.1×` faster; 100% `argmax` match across `T=2..8`), with zero-replay `sconv` ring-snapshot rollback in `0.62–2.19 ms`.

---

## Performance: Qwen3.6-35B-A3B (SQ4 + Built-in MTP)

Same machine (**Radeon 780M, Ryzen 7 8745HS, DDR5-5600, RADV**) vs. `llama.cpp` Vulkan (`llama-bench -ngl 99 -fa 1`, unsloth `Qwen3.6-35B-A3B-UD-Q4_K_M`, 20.6 GiB). Full breakdown and accuracy gates in [`PERFORMANCE.md`](PERFORMANCE.md).

| Workload | `llama.cpp` Vulkan (Q4_K_M) | `shifter-780m` Vulkan (SQ4) | Speedup |
|---|---:|---:|---:|
| **Prefill, 1,000 tokens** | 435 tok/s | **1,002 tok/s** (`1.00 s`) | **2.30×** |
| **Prefill, 4,000 tokens** | 427 tok/s | **1,202 – 1,205 tok/s** (`3.32 s`) | **2.82×** |
| **Prefill, 8,000 tokens** | 342 tok/s | **1,168 tok/s** (`6.85 s`) | **3.42×** |
| **Decode, short context (1-tok)** | 24.6 tok/s | **27.4 tok/s** (`36.4 ms`) | **1.11×** |
| **Decode, 8,000-token context (1-tok)** | 20.1 tok/s | **25.8 tok/s** (`38.8 ms`) | **1.28×** |
| **Decode + lossless MTP (`K=3`), coding / 1K** | 24.6 tok/s | **49.7 – 54.9 tok/s** | **2.02 – 2.23×** |
| **Decode + lossless MTP (`K=3`), `pos=4000` (`ids4000`)** | — | **43.3 tok/s** (`2.80 tok/rnd`, 72.2% accept) | — |
| **Decode + lossless MTP (`K=3`), 8K – 10K** | 20.1 tok/s | **36.4 – 47.1 tok/s** | **1.81 – 2.34×** |

- **MTP drafter breakdown:** With contiguous packed shortlist weights (`mtpHeadCore_`/`mtpHeadScale_`), GPU 2-pass `argmax + softmax` (`8` B readback), and LDS-staged Q in `attn_dec.comp` (`VGPRs: 128 → 80`, `12` waves/SIMD), 1 draft token takes **`2.31 ms` GPU / `2.74 ms` wall** at `pos=4000` (`vocab=65536`, `mtp.head = 1.295 ms` @ `~81 GB/s`, `mtp.attn_core = 0.140 ms`, `mtp.argmax = 0.013 ms`), **`1.62 ms` GPU / `1.91 ms` wall** at `pos=32` (`vocab=32768`), and `5.98 ms` GPU / `6.38 ms` wall on full `248,320` vocab.
- **Verification:** Small-batch `T=2..5` verify with barrier-free FP16 WMMA attention (`attn_dec_b.comp`) runs in `48.0 – 61.8 ms` (`maxKL <= 3.15e-3`, 100% `argmax` match) with parallel 30-layer GDN rollback (`2.6 – 3.1 ms`).

---

### Why it's fast
- **RDNA3 cooperative-matrix Vulkan shaders:** 256-thread `128×128` INT8, SQ4/5/6, and branchless SWAR SHI4 WMMA GEMMs with conflict-free 72-byte LDS, branchless global prefetch, compacted 1D MoE tile dispatch, coalesced 16-lane sparse outlier preload + 4-way MLP epilogues, row-local transposed `outlier_gather`, overlapped 2-segment `moe.shared.gate`, coalesced `packHalf2x16` FP16 stores, and biased SWAR SQ4/5/6 decoding.
- **Transposed Flash Attention & Chunkwise WMMA GDN:** Zero-spill transposed Flash Attention (`BN=64` for Qwen3.6, `BN=32` + Split-K for Inkling, `S^T = K @ Q^T`, `O^T = V^T @ P^T` with 100% in-register online softmax and zero manual `V` transpose), `B=32` parallel GDN recurrence with VGPR-resident FP32 state, zero-spill decode GDN kernels, fused ShortConv K-clip/V-RMSNorm, single-pass register-cached AttnRes mixing, and end-to-end FP16 prefill intermediates (keeping residual `x`, conv rings, and GDN state in exact FP32).
- **Speculative verification & drafting:** Barrier-free FP16 WMMA decode/verify attention (`attn_dec_b.comp`, `inkling_attn_b.comp`, and `dspark_attn.comp`), parallel 30-layer GDN rollback and zero-replay `sconv` ring rollback, packed shortlist heads with GPU `argmax + softmax`, and GPU indirect confidence early-exit.
- **Sparse paged KV & four-tier prefix cache:** Vulkan sparse virtual paged KV (`VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT`) commits physical slabs on demand (`~21.77 GiB` resident on Qwen3.6 even at 200K virtual context), paired with a four-tier prefix cache (`live` > `active` GPU snapshots > GPU-pinned system+tools snapshots > disk-persisted caches in `~/.cache/shifter-780m/`, including DSpark KV and taps).

## Build and run

Requirements: a C++20 compiler, `glslc`, `libvulkan` (Mesa RADV on Linux), and Python 3 for `serve.py`.

```sh
make                                   # pure Vulkan: build/engine + build/spv/*.spv
uv venv .venv && uv pip install --python .venv/bin/python numpy tokenizers jinja2 pillow
```

**Serve Qwen4-35B-A3B (SHI4 + SSD PLE + MTP + vision):**
```sh
./scripts/serve-qwen4.sh
# or directly (auto-detects mmproj-F16.gguf next to --model; pass --mmproj none to disable):
.venv/bin/python serve.py \
  --model models/qwen4/Qwen4-35B-A3B-SHI4-SQ6Head.gguf \
  --engram models/qwen4/Qwen4-35B-A3B-engram-Q8_0.gguf_file \
  --mmproj models/qwen4/mmproj-F16.gguf \
  --port 8000
```

**Serve Inkling-2-Mini (SHI4 + DSpark):**
```sh
./scripts/serve-inkling.sh
# or directly:
.venv/bin/python serve.py \
  --model models/inkling2/Inkling-2-Mini-SHI4.gguf \
  --draft models/inkling2/Inkling-2-Mini-DSpark.gguf \
  --port 8000
```

**Serve Qwen3.6-35B-A3B (SQ4):**
Download [`Qwen3.6-35B-A3B-SQ4.gguf`](https://huggingface.co/hif1000/Qwen3.6-35B-A3B-SQ4-GGUF) into `models/`, then run:

```sh
./scripts/serve-qwen36.sh
# or directly:
.venv/bin/python serve.py --model models/Qwen3.6-35B-A3B-SQ4.gguf --port 8000

curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is the capital of France?"}],
       "enable_thinking":false,"max_tokens":48,"temperature":0}'
```

`serve.py` auto-detects the model architecture (`qwen4exp` vs `inkling2_loop` vs `qwen35`), tokenizer, Jinja chat template, EOS tokens, and tool-call / reasoning-tag parsers. By default it sets `--spec-k 3 --mtp-vocab 65536` for Qwen4 and Qwen3.6, and `--spec-k 7 --mtp-vocab 0` when `--draft` is passed (disable speculative decoding with `--spec-k 0`). The four-tier prefix cache (`--cache-dir`) preserves prior-turn thinking by default (`preserve_thinking=True`, disable with `--no-preserve-thinking`) and runs utility title prompts ephemerally without clobbering live state. One request runs at a time.

### Thinking and sampling parameters

- **Qwen3.6-35B-A3B** uses a **binary thinking toggle** (on by default):
  1. `chat_template_kwargs.enable_thinking` (`true` / `false`)
  2. Top-level `enable_thinking` (`true` / `false`)
  3. OpenAI-style `reasoning_effort` (top-level, `chat_template_kwargs.reasoning_effort`, or `reasoning.effort`): `"none"` / `"off"` / `"disabled"` disables thinking; `"minimal"` / `"low"` / `"medium"` / `"high"` / `"xhigh"` / `"max"` enables it
  4. Ephemeral background utility requests default to off unless overridden; `--no-thinking` defaults thinking off server-wide
- **Inkling-2-Mini** supports both continuous **`reasoning_effort`** (`0.0–0.99`, or presets `"none"`=`0`, `"minimal"`=`0.1`, `"low"`=`0.2`, `"medium"`=`0.7`, `"high"`=`0.9` default, `"xhigh"`/`"max"`=`0.99`, via `reasoning_effort`, `reasoning.effort`, `chat_template_kwargs`, or `enable_thinking`) and a hard no-think prefill when thinking is turned off without `tools`.
- **Multi-turn thinking preservation:** `preserve_thinking` (top-level or in `chat_template_kwargs`, defaults to `true`; disable globally with `--no-preserve-thinking`).
- **Sampling parameters** (supported on `/v1/chat/completions` and `/v1/completions`, lossless with speculative decoding):
  - `temperature` (default `0.6`, `<= 0` for greedy), `top_p` (default `0.95`), `top_k` (default `20`), `min_p` (default `0.0`), `presence_penalty` (default `0.0`), `repetition_penalty` (default `1.0`, applied over generated tokens), and `seed`.

### Image input (Qwen4-35B-A3B)

With `mmproj-F16.gguf` placed next to the Qwen4 checkpoint (or passed explicitly via `--mmproj PATH`), `serve.py` loads the 27-layer F16 ViT + 2×2 `qwen3vl_merger` on Vulkan (`~889 MB` VRAM) and accepts OpenAI multimodal `messages[].content` parts (`{"type": "image_url", "image_url": {"url": ...}}` or `{"type": "image", "image_url": ...}`):

- Supported image URLs: `data:image/...;base64,...` data URIs, `http(s)://` URLs, and (when `--host` is loopback) `file://` URLs or local file paths.
- Images are resized with `smart_resize` (`32×32` patch-merge grid alignment, capped at `--image-max-tokens`, default `4096`), encoded on Vulkan via `vit_*.comp`, spliced directly into layer-0 embeddings across `<|image_pad|>` tokens with 3D interleaved MRoPE (`sections=[11, 11, 10]`, `freq_base=1e7`), and keyed in the in-memory/live KV prefix cache by `(image_token_id, sha256)` so distinct same-size images never collide. Pass `--mmproj none` to disable vision loading.

Recommended Qwen3.6-35B-A3B presets from Hugging Face:

| Preset | Thinking | `temperature` | `top_p` | `top_k` | `min_p` | `presence_penalty` | `repetition_penalty` |
|---|---|---:|---:|---:|---:|---:|---:|
| **Precise coding** (default) | on | `0.6` | `0.95` | `20` | `0.0` | `0.0` | `1.0` |
| **General reasoning** | on | `1.0` | `0.95` | `20` | `0.0` | `1.5` | `1.0` |
| **Non-thinking / instruct** | off (`enable_thinking: false`) | `0.7` | `0.8` | `20` | `0.0` | `1.5` | `1.0` |

### Prefill progress streaming (OpenAI SSE extension)

When calling `POST /v1/chat/completions` with `"stream": true`, `serve.py` sends the initial `{"role": "assistant"}` chunk immediately and then emits periodic **prefill progress chunks** roughly every **`0.5` seconds** while prompt tokens are being prefilled (before the first generated token arrives).

Each progress event is a valid OpenAI `chat.completion.chunk` SSE packet (`data: {...}\n\n`) with an empty `delta: {}`, `finish_reason: null`, and a top-level `"prefill"` object:

```json
{
  "id": "chatcmpl-0123456789abcdef0123456789abcdef",
  "object": "chat.completion.chunk",
  "created": 1733338000,
  "model": "qwen4-35b-a3b-shi4",
  "choices": [
    {
      "index": 0,
      "delta": {},
      "finish_reason": null
    }
  ],
  "prefill": {
    "done": 4096,
    "total": 12288,
    "prompt_tokens": 24576,
    "cached_tokens": 12288,
    "cache": "live@12288",
    "percent": 33.3,
    "tok_s": 910.2,
    "elapsed_s": 4.5,
    "eta_s": 9.0
  }
}
```

Field reference:

| Field | Type | Description |
|---|---|---|
| `done` | int | Uncached prompt tokens prefilled so far (`0..total`, monotonically non-decreasing) |
| `total` | int | Uncached prompt tokens requiring prefill (`prompt_tokens - cached_tokens`) |
| `prompt_tokens` | int | Total tokenized prompt length |
| `cached_tokens` | int | Prefix tokens reused from KV/state cache before prefilling started |
| `cache` | string | Prefix cache source (`"miss"`, `"live@N"`, `"snap@N"`, `"pinned@N"`, `"disk@N"`, or `"ephemeral"`) |
| `percent` | float | Completion percentage (`0.0`–`100.0`) |
| `tok_s` | float | Average prefill throughput so far (`done / elapsed_s`) |
| `elapsed_s` | float | Wall seconds elapsed since prefill started |
| `eta_s` | float | Estimated seconds remaining (`(total - done) / tok_s`, or `0.0` when complete / unknown) |

Client notes:
- **Backwards-compatible:** Standard OpenAI clients ignore `prefill` and treat `delta: {}` + `finish_reason: null` as a no-op heartbeat (which also prevents client TTFT timeouts on large prompts).
- **Completion signal:** If a request's prefill lasts long enough (`>= 0.5 s`) to emit progress chunks, one final chunk with `done == total`, `percent == 100.0`, and `eta_s == 0.0` is emitted before token generation begins. Short/fully-cached prompts under `0.5 s` emit no extra chunks.
- **Opt-out:** Set `"prefill_progress": false` or `"stream_options": {"include_prefill": false}` in the request JSON to suppress `prefill` chunks.

### OpenCode configuration

For **OpenCode** (v2.4+), put sampling parameters and `enable_thinking` / `reasoning_effort` under `"body"` (not `"settings"`, which `@ai-sdk/openai-compatible` drops from the HTTP payload) and set `"compatibility": {"reasoningField": "reasoning_content"}` so prior thinking blocks are sent back on follow-up turns and hit the live KV cache. Example `~/.config/opencode/opencode.json` covering both served model IDs (`qwen3.6-35b-a3b-sq4` and `inkling-2-mini`) with switchable presets and thinking variants:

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
        },
        "inkling-2-mini": {
          "name": "Inkling-2-Mini SHI4 + DSpark (780M)",
          "compatibility": {
            "reasoningField": "reasoning_content"
          },
          "limit": {
            "context": 204800,
            "output": 16384
          },
          "body": {
            "temperature": 1.0,
            "top_p": 1.0,
            "top_k": 0,
            "min_p": 0.0,
            "presence_penalty": 0.0,
            "repetition_penalty": 1.0,
            "reasoning_effort": "high"
          },
          "variants": [
            {
              "id": "no-thinking",
              "body": {
                "reasoning_effort": "none"
              }
            },
            {
              "id": "minimal",
              "body": {
                "reasoning_effort": "minimal"
              }
            },
            {
              "id": "low",
              "body": {
                "reasoning_effort": "low"
              }
            },
            {
              "id": "medium",
              "body": {
                "reasoning_effort": "medium"
              }
            },
            {
              "id": "high",
              "body": {
                "reasoning_effort": "high"
              }
            },
            {
              "id": "max",
              "body": {
                "reasoning_effort": "max"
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
build/engine --model models/qwen4/Qwen4-35B-A3B-SHI4-SQ6Head.gguf --engram models/qwen4/Qwen4-35B-A3B-engram-Q8_0.gguf_file --ids 760,6511,314,9338,369 --spec-k 3 --mtp-vocab 65536 --gen 64
build/engine --model models/inkling2/Inkling-2-Mini-SHI4.gguf --draft models/inkling2/Inkling-2-Mini-DSpark.gguf --ids 760,6511,314,9338,369 --spec-k 7 --gen 64
build/engine --model models/Qwen3.6-35B-A3B-SQ4.gguf --ids 760,6511,314,9338,369 --gen 32
```

Flags: `[--engram PATH] [--mmproj PATH] [--draft PATH] [--prefill] [--gen N] [--spec-k K] [--mtp-vocab V] [--capacity N] [--chunk 4096] [--layers-per-submit 2] [--timing]`.
Verification gates: `--check-decode`, `--check-mtp`, `--check-verify`, `--probe-vision`, `--trace`, `--layers`, `--probe`.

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
- Inkling-2-Mini SHI4 (`inkling2_loop`) and DSpark GGUF containers pack per-channel
  `int8-channel` / `SHI4` tensors and pre-folded Markov logits (`markov.fold.*`)
  via `tools/convert_inkling_shi4.cpp`, `tools/pack_inkling_shi4.py`, and
  `tools/pack_dspark.py`.

## Tools

- `tools/qwen4_ref.py`, `tools/convert_qwen4_shi4.cpp`, `tools/pack_qwen4_shi4.py`, `tools/patch_qwen4_sq6_head.py` — Qwen4-35B-A3B float64 oracle, SHI4/INT8/SQ6 converter, GGUF packer, and fast streaming SQ6-head patcher.
- `tools/inkling_ref.py`, `tools/dspark_ref.py`, `tools/convert_inkling_shi4.cpp`, `tools/pack_inkling_shi4.py`, `tools/pack_dspark.py`, `tools/verify_inkling_shi4.py` — Inkling-2-Mini + DSpark float64 oracles and SHI4/DSpark GGUF conversion/packing/verification pipeline.
- `tools/sqref.py` — Qwen3.6 numpy float64 reference (oracle), `--mode a8` emulates Shifter's arithmetic. `"The capital of France is"` -> `" Paris, a city renowned for"` (greedy).
- `tools/gguf_dump.py` — header and tensor table dump.

## Acknowledgments

Huge thanks to **Yufeng Huang** ([`@yufenghuang`](https://github.com/yufenghuang) /
[`hif1000`](https://huggingface.co/hif1000)) for creating
[Shifter](https://github.com/yufenghuang/shifter), designing the SQ4/SHI
native-integer quantization format ([*Shifter Quantization: Compact Representations for Native Integer Computation*](https://arxiv.org/abs/2611.33080)),
and releasing the [`hif1000/Qwen3.6-35B-A3B-SQ4-GGUF`](https://huggingface.co/hif1000/Qwen3.6-35B-A3B-SQ4-GGUF)
checkpoint. Shifter's protected-A8 and SQ4/5/6 representation is what makes
these integer WMMA prefill speeds possible on RDNA3.

Thanks also to the Qwen team for [`Qwen/Qwen3.6-35B-A3B`](https://huggingface.co/Qwen/Qwen3.6-35B-A3B), Intuit for **Inkling-2-Mini** and **DSpark**, and to **Ashley Hart** ([`ashhart/TensorFold`](https://github.com/ashhart/TensorFold), `vulkan_tf`) for inspiring the RDNA3 transposed register-softmax FlashAttention layout, `VK_KHR_pipeline_executable_properties` spill inspection, and Vulkan sparse virtual paged KV approach.

## License

Apache License 2.0 — see [`LICENSE`](LICENSE). Third-party `third_party/nlohmann/json.hpp` is MIT-licensed.
