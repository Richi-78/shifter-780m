#!/usr/bin/env python3
"""Compare real Qwen4-35B-A3B EXL3 3.17bpw vs BF16 (and test EXL3 FP16 vs INT8-1pass vs
INT8-residual vs INT8-WMMA prefill output fidelity on real Qwen4 tensors!)."""
import json, struct, math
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
    orig = x.shape
    a = x.reshape(-1, 128).astype(np.float64)
    h = 1
    while h < 128:
        a = a.reshape(-1, 128 // (2 * h), 2, h)
        u, v = a[:, :, 0, :].copy(), a[:, :, 1, :].copy()
        a[:, :, 0, :], a[:, :, 1, :] = u + v, u - v
        a = a.reshape(-1, 128)
        h *= 2
    return (a / math.sqrt(128.0)).reshape(orig)

def mul1_tables():
    s = np.arange(65536, dtype=np.uint64)
    h = (s * np.uint64(0x83DCD12D)) & np.uint64(0xFFFFFFFF)
    bsum = ((h & 0xFF) + ((h >> 8) & 0xFF) + ((h >> 16) & 0xFF) + ((h >> 24) & 0xFF)).astype(np.int32)
    fp16_val = (np.uint16(0x6400) + bsum.astype(np.uint16)).view(np.float16).astype(np.float32)
    k_inv = np.uint16(0x1EEE).view(np.float16).astype(np.float32)
    k_bias = np.uint16(0xC931).view(np.float16).astype(np.float32)
    lut_f16 = (fp16_val * k_inv + k_bias).astype(np.float16).astype(np.float32)
    # INT8 prefill quantization: q = (bsum - 509) >> 2, scale = 4 * k_inv
    lut_i8 = ((bsum - 509) >> 2).astype(np.float32) * (4.0 * k_inv)
    return lut_f16, lut_i8

LUT_F16, LUT_I8 = mul1_tables()

def decode_exl3_raw(trellis_u16, lut):
    KT, NT, W16 = trellis_u16.shape
    bits = W16 // 16
    words = bits * 8
    K, N = KT * 16, NT * 16
    u32 = trellis_u16.view(np.uint32).reshape(KT, NT, words)
    t = np.arange(256, dtype=np.int64)
    b0 = (t + 257) * bits - 16
    b1 = b0 + 16
    i0, i1 = (b0 >> 5) % words, ((b1 - 1) >> 5) % words
    s0 = ((-b1) & 31).astype(np.uint64)
    lane, j = t >> 3, t & 7
    m, col0 = lane & 3, lane >> 2
    n_loc = col0 + ((j >> 2) * 8)
    k_loc = (m * 2) + (j & 1) + (((j >> 1) & 1) * 8)
    merged = (u32[:, :, i0].astype(np.uint64) << np.uint64(32)) | u32[:, :, i1].astype(np.uint64)
    states = ((merged >> s0[None, None, :]) & np.uint64(0xFFFF)).astype(np.int32)
    W = np.empty((KT, NT, 16, 16), dtype=np.float32)
    W[:, :, k_loc, n_loc] = lut[states]
    return W.transpose(0, 2, 1, 3).reshape(K, N)

def read_gguf_bf16(path, target_names):
    with open(path, "rb") as f:
        assert f.read(4) == b"GGUF"
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        def rstr(): return f.read(struct.unpack("<Q", f.read(8))[0]).decode("utf-8", errors="replace")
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
            k = rstr(); t = struct.unpack("<I", f.read(4))[0]
            if k == "general.alignment": align = struct.unpack("<I", f.read(4))[0]
            else: skip_val(t)
        tensors = {}
        for _ in range(n_tensors):
            name = rstr(); nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            ggml_t, off = struct.unpack("<IQ", f.read(12))
            tensors[name] = (dims, ggml_t, off)
        data_start = ((f.tell() + align - 1) // align) * align
        out = {}
        for tn in target_names:
            if tn not in tensors: continue
            dims, ggml_t, off = tensors[tn]
            n_el = int(np.prod(dims))
            f.seek(data_start + off)
            raw = np.frombuffer(f.read(n_el * 2), dtype=np.uint16)
            arr = (raw.astype(np.uint32) << 16).view(np.float32) if ggml_t == 30 else raw.view(np.float16).astype(np.float32)
            out[tn] = arr.reshape(dims[::-1]).copy()
        return out

idx = json.load(open(f"{EXL3_DIR}/model.safetensors.index.json"))["weight_map"]
gguf = read_gguf_bf16(BF16_GGUF, ["blk.0.ffn_gate_shexp.weight", "blk.0.ffn_gate_exps.weight", "blk.0.ffn_down_exps.weight"])
rng = np.random.default_rng(7)

for exl_key, gguf_key, exp_idx in [
    ("model.language_model.layers.0.mlp.shared_expert.gate_proj", "blk.0.ffn_gate_shexp.weight", None),
    ("model.language_model.layers.0.mlp.experts.0.gate_proj", "blk.0.ffn_gate_exps.weight", 0),
    ("model.language_model.layers.0.mlp.experts.0.down_proj", "blk.0.ffn_down_exps.weight", 0),
]:
    st_file = f"{EXL3_DIR}/{idx[exl_key + '.trellis']}"
    tr = read_safetensor(st_file, exl_key + ".trellis")
    suh = read_safetensor(st_file, exl_key + ".suh").astype(np.float32)
    svh = read_safetensor(st_file, exl_key + ".svh").astype(np.float32)
    bits = tr.shape[-1] // 16
    W_bf16 = gguf[gguf_key][exp_idx] if exp_idx is not None else gguf[gguf_key] # [N, K]
    N, K = W_bf16.shape

    W_raw_f16 = decode_exl3_raw(tr, LUT_F16) # [K, N]
    W_raw_i8  = decode_exl3_raw(tr, LUT_I8)  # [K, N]

    # Simulate 64 random input activations (including a heavy outlier channel to stress-test!)
    X = rng.standard_normal((64, K)).astype(np.float32)
    X[:, 0] *= 15.0 # outlier stress test
    Y_bf16 = X @ W_bf16.T # [64, N]

    X_had = fwht_128(X * suh[None, :]).astype(np.float32)

    # 1. EXL3 FP16 exact
    Y_exl_f16 = fwht_128(X_had @ W_raw_f16) * svh[None, :]
    # 2. EXL3 INT8-WMMA prefill (INT8 act + INT8 mul1 weight)
    sc = np.max(np.abs(X_had), axis=1, keepdims=True) / 127.0
    X_i8 = np.clip(np.rint(X_had / sc), -127, 127) * sc
    Y_exl_i8wmma = fwht_128(X_i8 @ W_raw_i8) * svh[None, :]
    # 3. EXL3 INT8-1pass GEMV (exact mul1 weight + INT8 act)
    Y_exl_i8gemv = fwht_128(X_i8 @ W_raw_f16) * svh[None, :]
    # 4. EXL3 INT8-residual GEMV (exact mul1 weight + INT8+INT8 residual act)
    i1 = np.clip(np.rint(X_had / sc), -127, 127)
    r = X_had - i1 * sc
    sc2 = sc / 254.0
    i2 = np.clip(np.rint(r / sc2), -127, 127)
    X_res = i1 * sc + i2 * sc2
    Y_exl_res = fwht_128(X_res @ W_raw_f16) * svh[None, :]

    def err(Y, Ref):
        return np.linalg.norm(Y - Ref) / np.linalg.norm(Ref) * 100.0

    print(f"=== {exl_key.split('layers.0.')[1]} ({bits} bpw, {N}x{K}) ===")
    print(f"  vs BF16   : EXL3-FP16={err(Y_exl_f16, Y_bf16):.3f}% | EXL3-I8res={err(Y_exl_res, Y_bf16):.3f}% | EXL3-I8(1p)={err(Y_exl_i8gemv, Y_bf16):.3f}% | EXL3-I8WMMA={err(Y_exl_i8wmma, Y_bf16):.3f}%")
    print(f"  vs EXL3F16: EXL3-I8res={err(Y_exl_res, Y_exl_f16):.4f}% | EXL3-I8(1p)={err(Y_exl_i8gemv, Y_exl_f16):.4f}% | EXL3-I8WMMA={err(Y_exl_i8wmma, Y_exl_f16):.4f}%")
