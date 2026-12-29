// Weight staging for gemm_iqh.comp. The generic dec32 interface returns 32
// consecutive weights, but K-quants interleave several such spans in each
// byte. Split each 32-byte plane between two lanes instead, and consume the
// entire 256-weight block in four successive 64-column WMMA steps.
const bool K_PLANES = TYPE >= 10u && TYPE <= 13u; // Q2_K through Q5_K
const bool IQ4_PAIRS = TYPE == 20u || TYPE == 23u;
const uint K_STEPS = K_PLANES || TYPE == 23u ? 4u : 1u;

struct KPlanes {
  uvec4 qs[4]; // two planes for Q2_K/Q3_K, four for Q4_K/Q5_K
  uvec4 mask;
  float d, dmin;
  uint scaleHi;
};

KPlanes load_planes(uint64_t block, uint side) {
  KPlanes b;
  uint64_t src = block + side * 16u;
  if (TYPE == 11u) {
    // Q3_K has a 110-byte stride, so even the planes are only 2-byte aligned.
    [[unroll]] for (uint i = 0u; i < 4u; ++i) {
      b.mask[i] = ld32(src + 4u * i);
      b.qs[0][i] = ld32(src + 32u + 4u * i);
      b.qs[1][i] = ld32(src + 64u + 4u * i);
    }
    b.scaleHi = ld32(block + 104u);
    b.d = ldh(block + 108u);
  } else {
    if (TYPE == 13u) b.mask = V4U(src + 16u).v[0];
    uint64_t q = src + (TYPE == 13u ? 48u : 16u);
    [[unroll]] for (uint i = 0u; i < (TYPE == 10u ? 2u : 4u); ++i)
      b.qs[i] = V4U(q + 32u * i).v[0];
    uint64_t scales = block + (TYPE == 10u ? 80u : 0u);
    b.d = ldh(scales);
    b.dmin = ldh(scales + 2u);
  }
  return b;
}

void stage_planes(KPlanes b, uint64_t block, uint step, uint row, uint side) {
  [[unroll]] for (uint j = 0u; j < 2u; ++j) {
    uint sub = step * 2u + j; // 32-weight span within the block
    uvec4 code;
    float a, m;
    if (TYPE == 10u || TYPE == 11u) {
      code = (b.qs[step >> 1u] >> (2u * (sub & 3u))) & 0x03030303u;
      uint ix = sub * 2u + side; // scale per 16 weights
      if (TYPE == 10u) {
        uint sc = ld8(block + ix);
        a = b.d * float(sc & 15u);
        m = b.dmin * float(sc >> 4u);
      } else {
        code |= ((b.mask >> sub) & 0x01010101u) << 2u;
        uint lo = (ld8(block + 96u + (ix & 7u)) >> (4u * (ix >> 3u))) & 15u;
        uint hi = (b.scaleHi >> (8u * (ix & 3u) + 2u * (ix >> 2u))) & 3u;
        a = b.d * float(int(lo | (hi << 4u)) - 32);
        m = 4.0 * a;
      }
    } else {
      code = (b.qs[step] >> (4u * j)) & 0x0F0F0F0Fu;
      if (TYPE == 13u) code |= ((b.mask >> sub) & 0x01010101u) << 4u;
      uint sc, mn;
      scale_min_k4(sub, block + 4u, sc, mn);
      a = b.d * float(sc);
      m = b.dmin * float(mn);
    }
    // Same FP32 affine transform and FP16 rounding as dec32 + staging.
    uint base = row * KP + j * 16u + side * 8u;
    [[unroll]] for (uint i = 0u; i < 4u; ++i) {
      vec4 v = vec4((uvec4(code[i]) >> uvec4(0, 8, 16, 24)) & 255u) * a - vec4(m);
      Wsh[base + 2u * i] = packHalf2x16(v.xy);
      Wsh[base + 2u * i + 1u] = packHalf2x16(v.zw);
    }
  }
}

// IQ4_NL and IQ4_XS: one LDS lookup per packed byte, not per nibble.
// The signed codebook integers are exactly representable as halfs.
shared uint iq4Pairs[IQ4_PAIRS ? 256 : 1];
float iq4_value(uint nibble) {
  return float(bitfieldExtract(int(KVALUES_IQ4NL[nibble >> 2u]), int((nibble & 3u) * 8u), 8));
}

void stage_iq4(uint64_t block, uint sub, uint base) {
  float a = TYPE == 23u ? iq4_xs_scale(block, sub) : ldh(block);
  uvec4 data;
  if (TYPE == 23u) data = V4U(block + 8u + 16u * sub).v[0];
  [[unroll]] for (uint i = 0u; i < 8u; ++i) {
    uint ix = TYPE == 23u ? (data[i >> 1u] >> ((i & 1u) * 16u)) & 65535u : ld16(block + 2u + 2u * i);
    vec2 v0 = unpackHalf2x16(iq4Pairs[ix & 255u]) * a;
    vec2 v1 = unpackHalf2x16(iq4Pairs[ix >> 8u]) * a;
    Wsh[base + i] = packHalf2x16(vec2(v0.x, v1.x));
    Wsh[base + 8u + i] = packHalf2x16(vec2(v0.y, v1.y));
  }
}
