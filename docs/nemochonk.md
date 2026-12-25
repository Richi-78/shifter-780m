# Mistral 5 Nano / NemoChonk (experimental, text only)

Target: the single-file `nemochonk` GGUF from
[ISTA-DASLab, GSQ-RCO IQ3_XXS](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF).
Use the main model, **not** `mtp-*` or `mmproj-*`. Vision, speculative decoding, A4,
and routing overrides (`--moe-dynamic`, `--moe-k`, token-alpha) are not supported.
See the [initial full-model benchmarks and llama.cpp comparison](../results/nemochonk-iq3-xxs.md) on Radeon 780M. Batched prefill has been checked against serial execution across the DSA cutoff; long-context quality remains unverified.

## Build and run

```sh
make -j6 build/engine build/spv/.stamp
MODEL="$HOME/LLMs/Mistral5/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_XXS.gguf"
# Compare the digest with the SHA-256 on the file page before benchmarking.
sha256sum "$MODEL"
python3 tools/gguf_dump.py "$MODEL" --tensors  # reads the header through mmap
build/engine --model "$MODEL" --capacity 8192 --expert-cache-gib 8 \
  --io-backend auto --ids 1,3,1558,4 --gen 4 --timing

.venv/bin/python serve.py --model "$MODEL" --capacity 8192 \
  --expert-cache-gib 8 --io-backend auto --temperature 1 --top-p 1 --top-k 0
```

The server uses the embedded Tekken `tekken-num3` tokenizer, BOS/EOS and chat
settings, with model ID `nemochonk-nano-95b-a7b`. The template supports
`reasoning_effort` = `low`, `high` (default), or `max`; `--no-thinking` selects
`low`, not a hard off switch. The model's suggested `min_p` is `0.005` (request field).

A file with the correct length may still be incomplete. The loader checks tensor
ranges, types, layer geometry and the diagonal of the residual retention matrices.
An invalid retention error can indicate zero-filled weights. These inexpensive
checks **do not** replace verification of the full checksum.

## Execution and memory

- 40 blocks: 32 recurrent GDP mixers (three delta updates, one decay and read)
  and 8 MQA mixers with a signed, top-2048 token indexer. A block can have a
  dense FFN, a latent MoE, or no FFN. The metadata arrays determine the schedule.
- Three FP32 residual streams. The router and the 3072 → 768 latent projection
  read the pre-mixer shortcut. Top-10 uses sigmoid scores plus bias; weights use
  the unbiased probabilities, normalized and scaled. There is one shared expert.
  The cache never changes the chosen IDs. Each routed expert is **two** matrices,
  not a Qwen-style gate/up/down triple.
- All weights keep their GGUF encodings. Each matrix selects its own kernel;
  `gemv_ggml_f32` uses the existing GGML block decoder with FP32 activations.
  Embedding rows are read on demand; non-expert projections are resident.
  At 8192 tokens the eight packed FP32 K/V/index caches use 160 MiB in total.
- Streaming is automatic for this architecture. The IQ3_XXS file has about
  30.49 GiB of routed weights and 609.84 MiB of selected weights per token
  before cache hits. `--expert-cache-gib N` (positive integer, default 8) caps
  the expert slabs, **not** total process memory. Slots are divided evenly by
  count across the 28 MoE blocks and sized using their actual quantizations.
  Slabs are allocated lazily; allow space for resident weights, Vulkan, the OS,
  KV, and any session snapshots before increasing this budget.
- Host-coherent Vulkan slabs store complete compressed up/down pairs. The CPU
  pins hits and chooses LRU victims after fencing previous readers. Cache misses
  overlap the current mixer's and shared expert's GPU work. The next GPU submission
  consumes an address table in router order. Reset and snapshot restore do not
  invalidate immutable weights. `--timing` reports payload (not aligned physical
  disk bytes), and the fetch time overlaps GPU work: do not add it to total time.
- `--io-backend auto` tries `io_uring` with aligned `O_DIRECT` reads through a
  reusable one-layer staging area. Unsupported builds/filesystems fall back to
  buffered `pread`. `--io-backend io_uring` requires direct I/O and fails on errors;
  `--io-backend pread` forces the fallback. `pkg-config` auto-detects `liburing` at
  build time; `make WITH_URING=0` removes the dependency.
- Prefill runs layer by layer in microbatches of up to 12 tokens. The engine
  caps `--chunk` at the number of complete top-10 sets the cache can pin per
  layer (1 token with 1 GiB, 6 with 4 GiB, 12 with 8 GiB on this GGUF).
  Resident GGML projections reuse decoded weights across four tokens. Routing
  stays independent per token; duplicate experts within a batch share one slot.
  The GPU groups matching expert assignments in sets of four, two or one for
  both projections. Results go to the original token and top-10 rank before
  summation. `--timing` reports tiles versus assignments per microbatch; set
  `ENGINE_NEMO_UNGROUPED=1` to disable grouped computation without disabling
  batching or changing the SSD cache. Single-token decode is never grouped.
  GDP and causal attention remain ordered. Only the last token needs the head.
  Use `--chunk 1` or `ENGINE_SERIAL_PREFILL=1` for the serial reference.
  Perplexity and tracing use the serial path. `--trace` and `--hidden` use three contiguous
  streams per block (`[3,3072]`); `--probe` and `--layers` are not implemented.

## Checks

```sh
make test-nemochonk build/test_ggml_kernels
build/test_ggml_kernels
.venv/bin/python -m unittest discover -s tests
# Optional real-file check: identical logits across I/O backends, plus rollback.
NEMO_GGUF="$MODEL" NEMO_IO=io_uring .venv/bin/python -m unittest tests.test_nemochonk
```

The component tests cover score-bias routing, signed sparse selection including
cutoff ties, and GDP state/output against a scalar reference. The GGML kernel
suite checks both direct weights and a permuted expert address table. Agreement
between I/O backends checks streaming, not the math of the entire network;
compare logits against an independent implementation on the same tokens before
assuming full-model quality or publishing benchmarks.
