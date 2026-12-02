# Performance (Radeon 780M, Ryzen 7 8745HS, RADV, current numbers only)

Same machine, same model. Baseline: llama.cpp Vulkan build from
`~/Work/qwen-780m/build/llama-vulkan` with unsloth `Qwen3.6-35B-A3B-UD-Q4_K_M`
(20.6 GiB), `llama-bench -ngl 99 -fa 1 -p 1000,4000 -n 128 -r 2`.
shifter-780m: `build/engine --prefill` (1024-token chunks) and greedy decode,
wall time per token.

| | llama.cpp Q4_K_M | shifter-780m SQ4 |
|---|---:|---:|
| prefill 1,000 tokens | **435 tok/s** | 398 tok/s |
| prefill 4,000 tokens | **427 tok/s** | 348 tok/s |
| decode, short context | 24.6 tok/s | **25.4 tok/s** |
| decode, ~1,500-token context | | 24.8 tok/s |
| decode over HTTP (700 tokens) | | 25 tok/s |

Decode roof for this checkpoint: ~2.4 GB of weights per token (INT8
attention/GDN/shared expert, SQ4/5/6 experts and head) against a ~75 GB/s
measured stream rate, about 32 ms (~31 tok/s). The GPU step is ~38 ms at short
context; the gap is mostly dispatch/barrier overhead (~25 dispatches, ~16
barriers per layer).

Prefill at 1,000 tokens (2.5 s): GDN in-projection 0.54 s and experts 0.9 s
dominate; the INT8 WMMA GEMMs run at ~3 TOPS against a ~16 TOPS peak.

Accuracy gates (all current): greedy "The capital of France is" continues
" Paris, a city renowned for" as the float64 oracle does, KL 2e-4..2e-3 per
position; batched prefill vs serial prefill KL 1.5e-4 on 1,000 tokens.

## SHI4 checkpoints (2026-12-02)

WikiText-2 perplexity (ctx 512, 80 chunks): official SQ4 6.4812, llama.cpp
Q4_K_M 6.4725, SHI4 experts (A8) 6.4849, SHI4 experts with A4 6.5398, SHI4
everything (A8) 6.6586, SHI4 everything with A4 6.8894. Decode after a
1500-token prompt: SQ4 24.7 tok/s, SHI4 26.2, SHI4 experts 23.9. Details,
native INT4 kernel numbers and the MoE projection in `INT4.md`.
