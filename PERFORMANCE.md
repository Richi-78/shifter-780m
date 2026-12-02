# Performance (Radeon 780M, Ryzen 7 8745HS, RADV, current numbers only)

Same machine, same model. Baseline: llama.cpp Vulkan build from
`~/Work/qwen-780m/build/llama-vulkan` with unsloth `Qwen3.6-35B-A3B-UD-Q4_K_M`
(20.6 GiB), `llama-bench -ngl 99 -fa 1` (`-p 1000,4000,8000`; decode `-n 128`,
`-d 8000` for the long context). shifter-780m: `build/engine --prefill`
(1024-token chunks) and greedy decode, wall time per token. Measured
2026-12-02 (decode numbers vary by ~3% with desktop load).

| | llama.cpp Q4_K_M | shifter-780m SQ4 |
|---|---:|---:|
| prefill 1,000 tokens | 435 tok/s | **513 tok/s** |
| prefill 4,000 tokens | 427 tok/s | **504 tok/s** |
| prefill 8,000 tokens | 342 tok/s | **482 tok/s** |
| decode, short context | 24.6 tok/s | 24.6 tok/s |
| decode, ~1,500-token context | | 24.4 tok/s |
| decode, 8,000-token context | 20.1 tok/s | **23.1 tok/s** |

Decode is memory-bound: ~2.4 GB of weights per token (INT8 attention/GDN/
shared expert, SQ4/5/6 experts and head) at 65-75 GB/s measured per kernel.
At 8K context (42.6 ms): GDN in-projections 10.2 ms, routed + shared experts
10.4, head 5.2, GDN out 3.7, attention projections 3.7, decode attention 2.5.

Prefill at 8,000 tokens (16.6 s; stage times with `--timing`, which adds
timestamp overhead): GDN in-projection 3.7 s, experts 4.5 s (+1.7 s
activation quantization), attention 1.4 s, GDN recurrence 1.3 s, GDN out
1.2 s. Kernel benchmarks (`build/bench_*`, exact-reference checked):
INT8 GEMM 5.0-5.6 TOPS at the in-projection shapes (15.4 TOPS peak), SQ4
expert GEMMs 3.7 / 2.2 TOPS (gate-up / down, ~32 tokens per expert), flash
attention ~4.5 TFLOPS FP16, decode attention ~65 GB/s at 8K.

What changed on 2026-12-02: decode attention read key rows 16 bytes at a time
per thread (cache lines evicted between steps; 4x slower past 4K positions);
prefill flash attention was two-pass with per-wave global loads and spilled
(587 -> ~125 ms per layer at 8K); INT8 GEMMs loaded tiles straight from
memory with an LDS-bound occupancy and regathered outlier weight columns per
tile (now once per chunk: `outlier_union`, `outlier_gather`); SQ/SHI4 GEMMs
had no prefetch and multiplied empty token tiles.

Accuracy gates (all current): greedy "The capital of France is" continues
" Paris, a city renowned for" as the float64 oracle does, KL 2e-4..2e-3 per
position; batched prefill vs serial prefill KL 1.5e-4 on 1,000 tokens; decode vs batched
path at the end of a prompt (`--check-decode`) KL 1.3e-3 (1K) / 2.0e-4 (8K).
WikiText-2 perplexity (ctx 512, 80 chunks): SQ4 6.4827.

## SHI4 checkpoints (2026-12-02)

WikiText-2 perplexity (ctx 512, 80 chunks; before the 2026-12-02 attention
change, which moved SQ4 6.4812 -> 6.4827, SHI4 experts 6.4849 -> 6.4778,
SHI4 6.6586 -> 6.6605): official SQ4 6.4812, llama.cpp
Q4_K_M 6.4725, SHI4 experts (A8) 6.4849, SHI4 experts with A4 6.5398, SHI4
everything (A8) 6.6586, SHI4 everything with A4 6.8894. Decode after a
1500-token prompt: SQ4 24.7 tok/s, SHI4 26.2, SHI4 experts 23.9. Details,
native INT4 kernel numbers and the MoE projection in `INT4.md`.
