# Performance (Radeon 780M, Ryzen 7 8745HS, RADV, current numbers only)

Same machine, same model family. Baseline: llama.cpp Vulkan build from
`~/Work/qwen-780m/build/llama-vulkan` with unsloth `Qwen3.6-35B-A3B-UD-Q4_K_M`
(20.6 GiB), `llama-bench -ngl 99 -fa 1 -p 1000,4000 -n 128 -r 2`.

| | llama.cpp Q4_K_M | shifter-780m SQ4 |
|---|---:|---:|
| prefill 1,000 tokens | 435 tok/s | 278 tok/s |
| prefill 4,000 tokens | 427 tok/s | ~200 tok/s |
| decode (short context) | 24.6 tok/s | 22.3 tok/s |

Decode roof for this checkpoint: ~2.4 GB of weights per token (INT8
attention/GDN/shared expert, SQ4/5/6 experts and head) against a ~75 GB/s
measured stream rate, about 32 ms (~31 tok/s).
