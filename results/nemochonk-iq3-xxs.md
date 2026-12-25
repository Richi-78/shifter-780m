# NemoChonk Nano 95B-A7B Preview — first full-model checks

Ryzen 7 8845HS, Radeon 780M (RADV), 32 GB unified, Kingston NVMe, Linux 7.4. ISTA-DASLab GSQ-RCO IQ3_XXS, SHA-256 `2cf406d8e2e4d1ac09012c77a5e47a0933ff91d2a80b174dffa053b067285276`. Text only, top-10, FP32 activations, `--capacity 8192 --io-backend io_uring --timing --prefill --gen 129`, one fresh process per budget. Greedy generation, embedded template with `reasoning_effort=low`.

Prompt (67 tokens including template):

> Spiega in italiano come funziona la memoria virtuale su Linux. Includi un esempio, i vantaggi e gli svantaggi rispetto alla memoria fisica, la differenza tra swap e page cache, e come misurare la pressione sulla RAM. Scrivi almeno 250 parole.

| Expert cache cap (GiB) | Prefill tok/s | Decode tok/s | Decode p95 ms | Decode hit rate | Expert MiB/decode token |
|---:|---:|---:|---:|---:|---:|
| 1 | 8.6 | 8.1 | 160.9 | 40.1% | 363.3 |
| 4 | 12.1 | 12.6 | 94.5 | 68.5% | 188.7 |
| 8 | 11.7 | 14.6 | 77.7 | 82.3% | 105.0 |
| 16 | 9.0 | 14.7 | 79.9 | 91.6% | 50.2 |
| 19 | 11.0 | 14.8 | 80.1 | 92.5% | 45.2 |

128 timed decode steps (first prediction comes from prefill), no EOS in the sample. Throughput is engine wall time; latency is per-step. Payload excludes alignment and other SSD traffic. One run in order 16/8/4/1/19, not a steady-state or long-context benchmark. Small timing differences are inconclusive. The 8 GiB default trades some extra reads for memory headroom. All five full logit dumps were byte-identical. The real-file `tests.test_nemochonk` backend and snapshot checks also passed.

## Independent comparison

Local llama.cpp CPU build, mmap, 8 threads, no weight repacking, no GPU offload, FP32 K/V, flash attention disabled, context 512. Fed Shifter’s exact token IDs one at a time (teacher forcing); compared all 262144 logits at each prediction, including the final prompt position. KL is `KL(reference || Shifter)` in nats. The short case stops at the first EOS, excluding any subsequent CLI continuation.

| Prompt | Top-1 match | Reference choice in Shifter top 5 | Mean KL | Max KL |
|---|---:|---:|---:|---:|
| Qual è la capitale della Francia? Rispondi con una sola parola. | 30/31 | 31/31 | 0.00106 | 0.00948 |
| Linux prompt above | 127/129 | 129/129 | 0.00265 | 0.03108 |

All compared logits were finite. This is not numerical identity with llama.cpp or an evaluation of free-running answer quality. Neither prompt reaches the 2048-position DSA cutoff. The signed selector has separate synthetic tests.

## Batched prefill follow-up

Same device, GGUF, 8 GiB expert cache, `io_uring` and capacity 8192. One run per setting; timing excludes model load. The 195-token case appends the first 128 generated IDs to the Linux prompt. The 2051-token stress test repeats that sequence and truncates it; it measures execution, not text quality.

| Input tokens | Serial (`--chunk 1`) | `--chunk 4` | `--chunk 8` | Default (12) |
|---:|---:|---:|---:|---:|
| 67 | 11.1 tok/s | 14.2 tok/s | 14.6 tok/s | 12.0 tok/s |
| 195 | 14.3 tok/s | 18.2 tok/s | 18.0 tok/s | 19.2 tok/s |
| 2051 | 15.4 tok/s | — | — | 21.9 tok/s |

For each input, all tested batch sizes gave byte-identical FP32 logits at the last prompt position and two subsequent greedy decode positions. The final partial batch of the 2051-token case includes both dense and sparse attention across the 2048-position cutoff. Serial took 133.419 s versus 93.485 s batched. Cache hits include reuse within a microbatch.

## Grouped expert computation

On the 195-token input above, the default 12-token batches produced 32,962 expert tiles for 54,600 token/expert assignments per projection (39.6% fewer independent weight decodes). The router, reduction order and SSD cache are unchanged. This number is not a reduction in disk traffic or total GPU work.

| Mode | Three prefill times (s) | Median tok/s |
|---|---|---:|
| `ENGINE_NEMO_UNGROUPED=1` | 10.113, 10.127, 10.135 | 19.3 |
| Grouped (default) | 9.693, 9.753, 9.717 | 20.1 |

These six interleaved runs used the same build, `--chunk 12 --prefill --gen 3 --capacity 8192 --expert-cache-gib 8 --io-backend io_uring --timing`. Median throughput improved by 4.2%. The last prompt logits and both following decode logits matched the earlier ungrouped baseline byte for byte every time. Results depend on token overlap and storage latency; this comparison does not measure long-context or single-token speedups.
