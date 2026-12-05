# Qwen4-35B-A3B (`qwen4exp`) Technical Details

Model-specific architecture, vision pipeline, performance measurements, and tooling for **Qwen4-35B-A3B** on **AMD Radeon 780M (`gfx1103`, Zen 4 / Mesa RADV)**.

- **Shifter GGUF (target + MTP + tokenizer):** [`chrisjaustin/Qwen4-35B-A3B-SHI4-GGUF`](https://huggingface.co/chrisjaustin/Qwen4-35B-A3B-SHI4-GGUF) (`Qwen4-35B-A3B-SHI4.gguf`, `20.06 GiB`)
- **Companion SSD Engram + Vision Projector:** [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (`engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file`, `21.76 GB`, and `mmproj-F16.gguf`, `899 MB`)
- **Upstream Base Model:** [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- **Quick Start & API Docs:** [`../README.md`](../README.md) · [`../SERVING.md`](../SERVING.md) · [`../ARCHITECTURE.md`](../ARCHITECTURE.md)

---

## Architecture summary

- **Layers:** `40`-layer hybrid GDN-sigmoid + QSA Lightning Indexer block-sparse attention (`30` GDN + `10` QSA layers, giving `O(1)` top-512 sparse attention past `pos=2051`) + 4-stream Hyper-Connections.
- **Format & footprint:** `SHI4-G8` (`4.5 bpw`, `H512`) routed experts + `SQ6-G8A1S1` (`H512`) output head + `int8-channel` dense weights (`~22.4 GiB` Vulkan resident @ 65K MTP shortlist; `+ ~889 MB` VRAM when vision `mmproj-F16.gguf` is loaded).
- **External SSD Engram (PLE):** Layer-1 Per-Layer N-gram Embedding table (`160M` rows, `21.76 GB` in `Q8_0`; `Q5_1`, `IQ4_NL`, and `BF16` also supported) streamed asynchronously from NVMe SSD via a persistent 16-thread CPU/io pool overlapped with Layer-0 Vulkan work.
- **Built-in drafter:** `mtp.layers.0` QSA + Hyper-Connections (`--spec-k 3 --mtp-vocab 65536` packed shortlist default in `serve.py`).
- **Thinking control:** Binary `enable_thinking` (`true`/`false`) or tiered `reasoning_effort` (`"off"`, `"low"`, `"high"`, `"xhigh"`).

---

## Measured performance (Radeon 780M, Ryzen 7 8745HS, DDR5-5600, RADV)

Measured with `Qwen4-35B-A3B-SHI4-SQ6Head.gguf` (`~22.4 GiB` resident with 65K MTP) and SSD-backed `Qwen4-35B-A3B-engram-Q8_0.gguf_file`:

| Workload | Cold-engram (evicted NVMe) | Warm-engram | Notes |
|---|---:|---:|---|
| **Prefill, 1,000 tokens** | 600–651 tok/s (`1.54–1.67 s`) | **760 tok/s** (`1.32 s`) | Dense WMMA FA (`pos < 2051`) |
| **Prefill, 4,000 tokens** | **799–808 tok/s** (`4.95–5.01 s`) | **935–949 tok/s** (`4.22–4.28 s`) | Grouped masked WMMA QSA + async PLE prefetch |
| **Prefill, 8,000 tokens** | **807 tok/s** (`9.91 s`) | **940 tok/s** (`8.52 s`) | Linear scaling past `2K` via top-512 QSA |
| **Decode, 1.5K / 4K / 8K (1-tok)** | — | **22.1–22.5 tok/s** (`42.3–43.5 ms`) | `0.42–0.57 ms` wall-vs-GPU gap via Layer-0 PLE overlap |
| **Decode + lossless MTP (`K=3`), `4K` (`ids4000`)** | — | **34.1 tok/s** (`2.52 tok/rnd`, 66.7% accept) | `--mtp-vocab 65536`, `2.80 ms/draft` wall (`84.4%` step-1) |
| **Decode + lossless MTP (`K=3`), `1.5K / 8K` (WikiText-2)** | — | **25.1–26.3 / 25.7 tok/s** | `1.43–1.57 tok/rnd` |

---

## Kernel and architectural breakdown

- **0 register spills across all 113 RADV pipelines:**
  - **1-token decode (`42.5 ms` GPU vs Qwen3.6 `36.4–37.4 ms`):** `95%` of the GPU delta (`+5.20 ms`) comes directly from Qwen4's **4-stream Hyper-Connections** (`338.4 MB` of active INT8 HC weights per token across 40 layers, `4.34 ms` DRAM floor at `78 GB/s`). QSA sparse attention (`1.10 ms`) is already faster than Qwen3.6 dense GQA (`1.45 ms`) at `4K`, and Layer-0 async Vulkan submit overlap + a persistent 16-thread PLE pool hides the SSD n-gram lookup (`0.42–0.57 ms` wall-vs-GPU gap vs Qwen3.6's `0.95 ms`).
  - **4K & 8K prefill (`4179–4273 ms` cool / `4887 ms` steady-state 4K; `8.66 s` / `924 tok/s` steady-state 8K):** Driven by the 4-stream HC residual/mix traffic (`hc.attn 274 ms`, `hc.ffn 485 ms`, `combine 280 ms`, with `q4_hc_combine` hitting `98%` of DRAM peak and `q4_hc_up_mix_gemm` using coalesced `wu` outliers + `SW=16` L2 swizzle + end-to-end FP16 `cur` handoffs into `quant_h_2048`/`gemm_bf16_h`/`h512_rot_hh`), partially offset by faster GDN/router/attention projections (`-192 ms` vs Qwen3.6). FA3/FA4-inspired attention, QSA, and GDN kernel upgrades (bank-conflict-free in-register `V` transpose + `ColumnMajor` `Ps` eliminating all `1,088` `ds_load_u16_d16*` in `attn_fa` / `qwen4_qsa_fa` and all `448` in `gdn_rec_b`, branchless `V`/`next-K` prefetch overlapped with WMMAs, FA4 LPT causal scheduling + future-pool skipping in `qwen4_qsa_score_wmma`, parallel 256-bin subgroup-scan + 4-register-cached `qwen4_qsa_topk` cutting `qsa.topk` `3.6×` at 8K from `79.9 → 22.2 ms`, branchless `gemm_bf16` cutting `router` `-24%`, and warp-specialized `K_d^T` decay/transpose during GDN forward substitution) cut 8K `attn.core` by **`-27%`** (`956 → ~695 ms` normalized), `gdn.rec` by **`-5.8%`**, and dense `bench_fa` by **`1.35–1.38×`** (`87.6–88.3 → 63.7–65.4 ms`, `8.41–8.63 TFLOPS` useful).
- **MTP & verification:** Packed `SQ6` 65K shortlist drafts in **`2.80 ms` wall** (`6.67 ms` full vocab) with overlapped PLE prefetch during drafting; `T=2..5` grouped-union WMMA QSA verify runs in **`57.8–69.6 ms`** (`100%` `argmax` match, `3.3–4.1 ms` rollback).

---

## Vision encoder and 3D interleaved MRoPE

Qwen4 multimodal image input runs natively on Vulkan alongside text without re-quantizing the text checkpoint:

- **Vision encoder (`src/vision.cpp` + `src/shaders/vit_*.comp`):** Loads `mmproj-F16.gguf` (`~888.9 MB` VRAM) and executes `Conv3D(kt=2)` dual-patch projection, bilinear `align_corners=true` `48×48` position-embedding resize, the 27-layer F16 ViT (`1152`-dim, `16` heads, `4304` SwiGLU/GELU MLP zero-padded to `4320`, 4-wave `64×64` transposed WMMA FlashAttention in `vit_attn.comp` with LDS-staged `Q`, in-register `V` transpose, and `32 KB` LDS / 2 WGs per CU, plus 256-thread `128×128` `SW=4` branchless WMMA `vit_gemm_f16.comp` at `18.4 KB` LDS / 3 WGs per CU), `v.post_ln`, and 2×2 `qwen3vl_merger` (`2048` output dim).
- **Vision accuracy & speed (`--probe-vision`):** A `128×96` probe image encodes to `12 × 2048` embeddings in **`33.64 ms`** (`cos = 0.99999329` vs FP64 oracle). With WMMA `vit_attn.comp` + `128×128` `vit_gemm_f16.comp`, full 27-layer encoding runs **`512×512`** (`1,024` patches) in **`242.4 ms`** (down from `1,176 ms`, **`4.85×` faster**, `cos = 0.99999827` vs scalar baseline), **`768×768`** (`2,304` patches) in **`~650–824 ms`** (previously hit >10 s GPU TDR timeout), and **`1024×1024`** (`4,096` patches) in **`1,338.8 ms`**.
- **3D interleaved MRoPE & splicing:** Layer-0 residual splices ViT outputs directly over `<|image_pad|>` (`248056`) positions (while keeping `248056` as the PLE n-gram token ID). `attn_prep.comp`, `qwen4_qsa_prep.comp`, and `qwen4_qsa_pool.comp` apply 3D interleaved MRoPE (`sections=[11, 11, 10]`, `freq_base=1e7`) and propagate `ropeDelta_` across decode, speculative verification, MTP drafting, and snapshots.
- **Server caching (`serve.py`):** Resizes images with `smart_resize` (`32×32` patch-merge grid, capped at `--image-max-tokens 4096`), caches decoded inputs in an in-memory 32-entry LRU cache, and keys live/snapshot KV prefixes by `(248056, sha256)` so distinct same-size images never collide.

---

## Direct CLI and tools

```sh
build/engine \
  --model models/qwen4/Qwen4-35B-A3B-SHI4.gguf \
  --engram models/qwen4/Qwen4-35B-A3B-engram-Q8_0.gguf_file \
  --mmproj models/qwen4/mmproj-F16.gguf \
  --ids 760,6511,314,9338,369 --spec-k 3 --mtp-vocab 65536 --gen 64
```

Conversion & oracle tooling: `tools/qwen4_ref.py`, `tools/convert_qwen4_shi4.cpp`, `tools/pack_qwen4_shi4.py`, `tools/patch_qwen4_sq6_head.py`.
