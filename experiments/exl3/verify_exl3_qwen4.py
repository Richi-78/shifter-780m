#!/usr/bin/env python3
"""Verify our exact EXL3 bitshift trellis + mul1 + two-sided H128 decoder
against REAL Qwen4-35B-A3B BF16 weights (and compare against SHI4)."""
import json, struct, math, os
import numpy as np

EXL3_DIR = "models/qwen4-exl3-3.17bpw"
BF16_GGUF = "models/qwen4/Qwen4-35B-A3B-BF16-00001-of-00003.gguf"

def read_safetensor(path, name):
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len))
        info = hdr[name]
        off0, off1 = info["data_offsets"]
        f.seek(8 + hdr_len + off0)
        raw = f.read(off1 - off0)
    dtype_map = {"F16": np.float16, "BF16": np.uint16, "I16": np.uint16, "I32": np.int32, "F32": np.float32}
    return np.frombuffer(raw, dtype=dtype_map[info["dtype"]]).reshape(info["shape"]).copy()

def fwht_128(x):
    """Normalized 128-point Walsh-Hadamard transform along the last axis."""
    orig = x.shape
    a = x.reshape(-1, 128).astype(np.float64)
    h = 1
    while h < 128:
        a = a.reshape(-1, 128 // (2 * h), 2, h)
        u = a[:, :, 0, :].copy()
        v = a[:, :, 1, :].copy()
        a[:, :, 0, :] = u + v
        a[:, :, 1, :] = u - v
        a = a.reshape(-1, 128)
        h *= 2
    return (a / math.sqrt(128.0)).reshape(orig)

def mul1_table():
    """Precompute exact mul1 FP16 codebook for all 65536 16-bit states."""
    s = np.arange(65536, dtype=np.uint64)
    h = (s * np.uint64(0x83DCD12D)) & np.uint64(0xFFFFFFFF)
    bsum = (h & 0xFF) + ((h >> 8) & 0xFF) + ((h >> 16) & 0xFF) + ((h >> 24) & 0xFF)
    fp16_bits = (np.uint16(0x6400) + bsum.astype(np.uint16))
    fp16_val = fp16_bits.view(np.float16).astype(np.float32)
    k_inv = np.uint16(0x1EEE).view(np.float16).astype(np.float32)
    k_bias = np.uint16(0xC931).view(np.float16).astype(np.float32)
    return (fp16_val * k_inv + k_bias).astype(np.float16).astype(np.float32)

MUL1_LUT = mul1_table()

def decode_exl3_matrix(trellis_u16, suh, svh):
    """Decode [KT, NT, 16*bits] trellis into [N, K] float32 matrix W_hat.
    Remember: EXL3 computes y = x @ W_eff where W_eff has shape [K, N],
    so W_hat (transposed [N, K] for standard y = W_hat @ x) is W_eff.T."""
    KT, NT, W16 = trellis_u16.shape
    bits = W16 // 16
    words = bits * 8 # uint32 per tile
    K, N = KT * 16, NT * 16
    u32 = trellis_u16.view(np.uint32).reshape(KT, NT, words)

    # Precompute bit extraction indices for all 256 positions t = lane*8 + j
    t = np.arange(256, dtype=np.int64)
    b0 = (t + 257) * bits - 16
    b1 = b0 + 16
    i0 = (b0 >> 5) % words
    i1 = ((b1 - 1) >> 5) % words
    s0 = ((-b1) & 31).astype(np.uint64)

    # Map t -> (k_local, n_local)
    lane = t >> 3
    j = t & 7
    m = lane & 3
    col0 = lane >> 2
    n_loc = col0 + ((j >> 2) * 8)
    k_loc = (m * 2) + (j & 1) + (((j >> 1) & 1) * 8)

    # Vectorized decode across all KT*NT tiles
    a = u32[:, :, i0].astype(np.uint64)
    b = u32[:, :, i1].astype(np.uint64)
    merged = (a << np.uint64(32)) | b
    states = ((merged >> s0[None, None, :]) & np.uint64(0xFFFF)).astype(np.int32)
    vals = MUL1_LUT[states] # [KT, NT, 256]

    W = np.empty((KT, 16, NT, 16), dtype=np.float32)
    W[:, k_loc, :, n_loc] = vals.transpose(2, 0, 1) # wait: let's index cleanly
    # Actually vals is [KT, NT, 256] -> reorder axis
    W = np.empty((KT, NT, 16, 16), dtype=np.float32)
    W[:, :, k_loc, n_loc] = vals
    W = W.transpose(0, 2, 1, 3).reshape(K, N) # [K, N]

    # Apply two-sided H128 + suh (K) + svh (N):
    # Forward pass: y = svh * H128( (H128(suh * x)) @ W )
    # Since H128 is symmetric orthogonal:
    # W_eff = diag(suh) @ H128 @ W @ H128 @ diag(svh)
    W = fwht_128(W)                  # right-multiply by H128 along N (last axis)
    W = fwht_128(W.T).T              # left-multiply by H128 along K (first axis)
    W = suh.astype(np.float32)[:, None] * W * svh.astype(np.float32)[None, :]
    return W.T # return [N, K] matching PyTorch/GGUF convention

# Quick GGUF tensor reader for BF16 comparison
def read_gguf_bf16(path, target_names):
    with open(path, "rb") as f:
        magic = f.read(4)
        assert magic == b"GGUF"
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        def rstr():
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8", errors="replace")
        def skip_val(t):
            if t in (0, 1, 7): f.seek(1, 1)
            elif t in (2, 3): f.seek(2, 1)
            elif t in (4, 5, 6): f.seek(4, 1)
            elif t in (10, 11, 12): f.seek(8, 1)
            elif t == 8: rstr()
            elif t == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                for _ in range(cnt): skip_val(et)
        align = 32
        for _ in range(n_kv):
            k = rstr()
            t = struct.unpack("<I", f.read(4))[0]
            if k == "general.alignment":
                align = struct.unpack("<I", f.read(4))[0]
            else:
                skip_val(t)
        tensors = {}
        for _ in range(n_tensors):
            name = rstr()
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            ggml_t, off = struct.unpack("<IQ", f.read(12))
            tensors[name] = (dims, ggml_t, off)
        data_start = ((f.tell() + align - 1) // align) * align
        out = {}
        for tn in target_names:
            if tn not in tensors: continue
            dims, ggml_t, off = tensors[tn]
            # ggml_t == 30 is BF16, 0 is F32, 1 is F16
            n_el = 1
            for d in dims: n_el *= d
            f.seek(data_start + off)
            if ggml_t == 30: # BF16
                raw = np.frombuffer(f.read(n_el * 2), dtype=np.uint16)
                arr = (raw.astype(np.uint32) << 16).view(np.float32)
            elif ggml_t == 1:
                arr = np.frombuffer(f.read(n_el * 2), dtype=np.float16).astype(np.float32)
            else:
                arr = np.frombuffer(f.read(n_el * 4), dtype=np.float32)
            # GGUF dims are reversed relative to numpy row-major
            out[tn] = arr.reshape(dims[::-1]).copy()
        return out, list(tensors.keys())

idx = json.load(open(f"{EXL3_DIR}/model.safetensors.index.json"))["weight_map"]
tests = [
    ("model.language_model.layers.0.linear_attn.in_proj_qkv", "blk.0.attn_qkv.weight"),
    ("model.language_model.layers.0.linear_attn.out_proj", "blk.0.ssm_out.weight"),
    ("model.language_model.layers.0.mlp.shared_expert.gate_proj", "blk.0.ffn_gate_shexp.weight"),
    ("model.language_model.layers.0.mlp.experts.0.gate_proj", "blk.0.ffn_gate_exps.weight"),
    ("model.language_model.layers.0.mlp.experts.0.down_proj", "blk.0.ffn_down_exps.weight"),
]

gguf_data, all_gguf_names = read_gguf_bf16(BF16_GGUF, [g for _, g in tests])
print("Loaded GGUF tensors:", {k: v.shape for k, v in gguf_data.items()})

for exl_key, gguf_key in tests:
    st_file = f"{EXL3_DIR}/{idx[exl_key + '.trellis']}"
    tr = read_safetensor(st_file, exl_key + ".trellis")
    suh = read_safetensor(st_file, exl_key + ".suh")
    svh = read_safetensor(st_file, exl_key + ".svh")
    bits = tr.shape[-1] // 16
    W_exl = decode_exl3_matrix(tr, suh, svh)
    if gguf_key in gguf_data:
        W_bf16 = gguf_data[gguf_key]
        if W_bf16.ndim == 3: W_bf16 = W_bf16[0] # expert 0
        cos = float(np.sum(W_exl * W_bf16) / (np.linalg.norm(W_exl) * np.linalg.norm(W_bf16)))
        rel_l2 = float(np.linalg.norm(W_exl - W_bf16) / np.linalg.norm(W_bf16))
        print(f"{exl_key:60s} ({bits} bpw, {W_exl.shape}): cos={cos:.6f}, rel_L2={rel_l2*100:.2f}%")
    else:
        print(f"{exl_key:60s} ({bits} bpw, {W_exl.shape}): decoded std={W_exl.std():.5f} (not in shard 1)")
