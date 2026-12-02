# Performance (Radeon 780M, Ryzen 7 8745HS, RADV, current numbers only)

Same machine, same model. Baseline: llama.cpp Vulkan build from
`~/Work/qwen-780m/build/llama-vulkan` with unsloth `Qwen3.6-35B-A3B-UD-Q4_K_M`
(20.6 GiB), `llama-bench -ngl 99 -fa 1` (`-p 1000,4000,8000`; decode `-n 128`,
`-d 8000` for the long context). shifter-780m: `build/engine --prefill`
(4096-token chunks, 4 layers/submit) and greedy decode, wall time per token.
Measured 2026-12-02 (decode numbers vary by ~3% with desktop load).

| | llama.cpp Q4_K_M | shifter-780m SQ4 | vs. llama.cpp |
|---|---:|---:|---:|
| prefill 1,000 tokens | 435 tok/s | **738 tok/s** (`1.35 s`) | **1.70×** |
| prefill 4,000 tokens | 427 tok/s | **892 tok/s** (`4.49 s`) | **2.09×** |
| prefill 8,000 tokens | 342 tok/s | **865 tok/s** (`9.25 s`) | **2.53×** |
| decode, short context (1-tok) | 24.6 tok/s | **27.4 tok/s** (`36.4 ms`) | **1.11×** |
| decode, 8,000-token context (1-tok) | 20.1 tok/s | **25.6 tok/s** (`39.0 ms`) | **1.27×** |
| decode + MTP (`K=3`, 65K shortlist), coding / 1K | 24.6 tok/s | **47.4 – 54.9 tok/s** | **1.93 – 2.23×** |
| decode + MTP (`K=3`, 65K shortlist), 8K–10K | 20.1 tok/s | **33.3 – 47.1 tok/s** | **1.66 – 2.34×** |

## MTP Speculative Decoding (lossless, 2026-12-02)

Uses the checkpoint's built-in `mtp.layers.0` (`blk.40`, `845 MiB` INT8 + `1`
extra KV layer) and frequency-ranked `mtp_proposal.token_ids` shortlist
(`--spec-k 3 --mtp-vocab 65536`, default in `serve.py`). Exact greedy matching
at `temperature = 0` and exact lossless Leviathan rejection sampling at
`temperature > 0`:

- **Short-context coding (`serve.py`, `temp=0.6`, streaming):** **51.7 tok/s** (`3.46 tok/rnd`, 83.1% accept) on fresh code generation, **54.9 tok/s** (`3.83 tok/rnd`, 95.7% accept) on code edits.
- **1K technical markdown (`ids1000.txt`, greedy):** **47.4 tok/s** (`3.20 tok/rnd`, 75.2% accept) vs `26.9 tok/s` baseline (**1.76×**).
- **10K OpenCode sessions (`opencode run`, `pinned@9984` / `live@10249`):** **35.5 – 47.1 tok/s** (`2.79–3.67 tok/rnd`) vs `~25 tok/s` baseline (**1.42–1.88×**).
- **8K high-entropy prose (`ids8000.txt`, greedy):** **33.3 tok/s** at `K=3, 65K` (`34.2 tok/s` at `K=2, 32K`) vs `25.4 tok/s` baseline (**1.31–1.35×**).
- **Prefill overhead:** **<1%** (`9.020 s` vs `9.021 s` at 8K — prefill only runs MTP input projection + attention QKV + RoPE, skipping MTP attention core and MoE).
- **Small-batch verification (`T=4` @ 8K):** **62.5 ms** total (`gdn.in` 10.2 ms, `moe.gateup` 14.3 ms, `moe.down` 9.5 ms, `attn.core` 6.6 ms, `head` 5.2 ms for all 4 full-vocab logit vectors). Zero-copy `state_`/`specState_` swap on full accept (`0 ms`); exact FP32 GDN replay rollback on partial accept (`~3.7–4.0 ms`).
- **MTP draft latency:** `1.81 ms` (`32K` shortlist), `2.59 ms` (`65K`), `4.04 ms` (`131K`), `6.10 ms` (full `248K` vocab).
- **Memory & cache persistence:** `24.66 GiB` resident at `131072` context (`+1.1 GiB` vs non-MTP, within `29.7 GiB` budget). Disk-persisted pinned system-prompt KV snapshots (`~278 MiB` at 10K, including MTP KV and `lastHidden`) save in `0.15 s` and reload at server startup in `0.04 s`.

Decode is memory-bandwidth bound (~85–88% of DDR5-5600 practical ceiling):
~2.68 GB of weights and state per token at 8K context (INT8 attention/GDN/
shared expert, SQ4/5/6 routed experts and head, GDN state RMW, FP16 KV) at
70–80 GB/s on the major kernels. Steady-state 8K decode is ~39.0 ms/tok
(clean tokens down to 38.7 ms); short-context decode is ~36.4 ms/tok.

Prefill at 8,000 tokens (`9.25 s` wall / `9.21 s` GPU time with `--timing`):
`gdn.in` 2.26 s, `moe.gateup` 1.58 s, `moe.down` 1.15 s, `attn.core` 0.85 s,
`gdn.out` 0.81 s, `attn.in` 0.59 s, `gdn.rec` 0.47 s, `moe.quant1` 0.34 s,
`combine_moe` 0.27 s, `attn.out` 0.24 s, `gdn.conv` 0.21 s, `router.gemm`
0.15 s, `norm` 0.15 s, `moe.quant2` 0.12 s, `router` 0.01 s.
Kernel microbenchmarks (`build/bench_*`, exact-reference checked):
- Dense INT8 GEMM (`gemm_i8.comp`, `128×128`): **6.11 TOPS** (`gdn.in`), **5.35 TOPS** (`attn.in`) vs 15.4 TOPS peak.
- SQ4 expert GEMMs (`bench_moe_vk`, T=1024): 3.69 / 2.22 TOPS (gate/up / down); `gemm_sq128.comp` (`128×128`, 256 threads) used for `Tn >= 1536`.
- Prefill Flash Attention (`attn_fa.comp`, `BC=32`, 8K): **83–84 ms/layer (6.6 TFLOPS useful)**.
- Decode attention (`attn_dec.comp`, coalesced 32-lane `H8` K loads + `V_FMA_MIX_F32`): **~400 µs/layer at 8K**, rel err `≤ 7.4e-7`.

Key RDNA3 (gfx1103) optimizations landed on 2026-12-02:
- **Dense & MoE WMMA GEMMs:** 256-thread `128×128` conflict-free 72-byte LDS (`ds_load_b64`) INT8 (`gemm_i8.comp`) and SQ4/5/6 (`gemm_sq128.comp`) tiles with `SW=4` L2 swizzling, biased full-rate SWAR SQ4/5/6 decoding (eliminating quarter-rate 32-bit multiplies), `vkCmdDispatchIndirect` MoE tile sizing, FP16 prefill MoE intermediates (`gu`/`yd`), `chunk=4096` / `layersPerSubmit=4`, and overlapped `moe.shared` prep/GEMMs.
- **Warp-resident H512 quantization & fusions:** Barrier-free wave32 H512 (`quant.comp` via DPP / `V_PERMLANEX16_B32`), shared pre-rotation (`h512_rot.comp`), fused SwiGLU+quant (`SWIGLU=1`), fused residual combine + RMSNorm (`combine_norm.comp`, `combine_moe_norm.comp`), and FP16 WMMA `gemm_bf16.comp` / vectorized `gemv_bf16.comp`.
- **GDN linear attention:** Chunkwise `B=32` parallel FP16 WMMA recurrence (`gdn_rec_b.comp`: 16 waves, 0 spills, VGPR-resident FP32 state, exact FP32 forward substitution, fused RMSNorm+SiLU), barrier-free `F4` parallel `gdn_conv_b.comp` / `gdn_conv.comp`, and fused decode `gdn_rec.comp`.
- **Flash & decode attention:** Zero-spill `BC=32` `attn_fa.comp` (`128` VGPRs, 8 waves/SIMD, split partner-wave softmax, `exp2()` scaling, conflict-free `Vt`/`Ps`) and coalesced 128-bit `H8` `attn_dec.comp`.

Accuracy gates (all current):
- Greedy `"The capital of France is"` continues `" Paris, a city renowned for its rich"` (exact float64 oracle match, identical with `--spec-k 3`).
- Decode vs. batched prefill (`--check-decode`): `KL(prefill||decode) = 8.19e-5` at 1K (`1.72e-4` with `--mtp`, `argmax 328 == 328`), `1.79e-4` at 8K (`argmax 8049 == 8049`).
- Small-batch speculative verification & GDN rollback (`--check-verify`, `T=2..5` @ 8K): `maxKL <= 1.25e-4`, post-rollback `nextKL <= 6.02e-5`, 100% `argmax` match.
- Microbenchmarks: `bench_gemm_vk` exact, `bench_moe_vk` exact, `bench_fa` rel err `4.06e-4`, `bench_attn` rel err `≤ 7.43e-7`.
- WikiText-2 perplexity (ctx 512, 80 chunks, measured before the final prefill speedups): SQ4 `6.4827`.

## SHI4 checkpoints (2026-12-02)

WikiText-2 perplexity (ctx 512, 80 chunks; baseline measurements from `INT4.md`):
official SQ4 `6.4812` (`6.4827` post-attention rewrite), llama.cpp Q4_K_M `6.4725`,
SHI4 experts (A8) `6.4849` (`6.4778` post-attention), SHI4 experts with A4 `6.5398`,
SHI4 everything (A8) `6.6586` (`6.6605`), SHI4 everything with A4 `6.8894`.
Decode after a 1500-token prompt (pre-fusion baseline): SQ4 `24.7 tok/s`,
SHI4 `26.2`, SHI4 experts `23.9`. Details, native INT4 kernel numbers and the
MoE projection in `INT4.md`.
