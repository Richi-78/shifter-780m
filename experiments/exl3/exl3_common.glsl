// Shared EXL3 bitshift trellis extraction & mul1 procedural codebook helpers (pure Vulkan RDNA3).
// Included by exl3_gemv_*.comp and exl3_gemm_*.comp.
#include "../../src/shaders/common.glsl"

// mul1 constants (exact IEEE-754 FP16 bit patterns from exllamav3 codebook.cuh):
//   0x1eee = 1774 / 262144 = 0.00676727294921875
//   0xc931 = -10.3828125  (note: half(0xc931): sign=1, exp=18->2^3=8, mant=0x131=305 -> -(1+305/1024)*8 = -10.3828125)
const float16_t MUL1_K_INV_H  = float16_t(0.00676727294921875); // 0x1eee
const float16_t MUL1_K_BIAS_H = float16_t(-10.3828125);         // 0xc931
const float     MUL1_K_INV_F  = 0.00676727294921875;
const float     MUL1_K_BIAS_F = -10.3828125;
// Exact scale for INT8-quantized mul1 weights: q = (byte_sum - 509) >> 2, scale = 4 * K_INV
const float     MUL1_I8_SCALE = 4.0 * 0.00676727294921875;

// Funnel shift right: low 32 bits of (((uint64_t)hi << 32) | lo) >> (s & 31)
uint fshf_r(uint lo, uint hi, uint s) {
  s &= 31u;
  return s == 0u ? lo : ((lo >> s) | (hi << (32u - s)));
}

// Funnel shift right for s in [0, 47]
uint fshift_any(uint lo, uint hi, uint s) {
  if (s >= 32u) return hi >> (s - 32u);
  return s == 0u ? lo : ((lo >> s) | (hi << (32u - s)));
}

// mul1 32-bit hash: (w & 0xFFFF) * 0x83DCD12D (mod 2^32)
// MUL_MODE == 0: plain 32-bit multiply -> ACO emits quarter-rate v_mul_lo_u32
// MUL_MODE == 1: 24-bit split multiply using 0x83 = 0x80 + 0x03 (bit-31 XOR prevents NIR/glslc
//                from folding back into a 32-bit mul!) -> forces full-rate v_mul_u32_u24!
uint mul1_hash(uint w, const uint MUL_MODE) {
  uint s = w & 0xFFFFu;
  if (MUL_MODE == 0u) {
    return s * 0x83DCD12Du;
  } else {
    // 0x83DCD12D = 0x00DCD12D + (3 << 24) + (1 << 31)
    // Both s (<= 0xFFFF) and 0x00DCD12D (< 2^24) fit in 24 bits -> full-rate v_mul_u32_u24!
    // Adding (s << 31) mod 2^32 is exact bitwise XOR with (s << 31), which prevents algebraic re-folding.
    uint lo = s * 0x00DCD12Du;
    uint hi3 = (s + (s << 1u)) << 24u;
    return (lo + hi3) ^ (s << 31u);
  }
}

// Decode pair of mul1 codewords directly into packed f16vec2 (zero int-to-float conversion!).
// Uses dotPacked4x8EXT(prod, 0x01010101u) + 0x6400u -> exact FP16 bit pattern of (1024 + byte_sum).
f16vec2 decode_mul1_f16x2(uint w0, uint w1, const uint MUL_MODE) {
  uint p0 = mul1_hash(w0, MUL_MODE);
  uint p1 = mul1_hash(w1, MUL_MODE);
  uint h0 = dotPacked4x8EXT(p0, 0x01010101u) + 0x6400u;
  uint h1 = dotPacked4x8EXT(p1, 0x01010101u) + 0x6400u;
  f16vec2 f = unpackFloat2x16((h0 & 0xFFFFu) | (h1 << 16u));
  return fma(f, f16vec2(MUL1_K_INV_H), f16vec2(MUL1_K_BIAS_H));
}

// Decode single mul1 codeword into signed int8 byte (in low 8 bits), matching exllamav3 reconstruct_int8:
// q = (byte_sum - 509) >> 2 in [-128, 127], zero clipping.
uint decode_mul1_i8_byte(uint w, const uint MUL_MODE) {
  uint p = mul1_hash(w, MUL_MODE);
  int s = int(dotPacked4x8EXT(p, 0x01010101u)) - 509;
  return uint(s >> 2) & 0xFFu;
}

// Splat low 8 bits across all 4 bytes of a uint32.
uint splat_u8(uint b) {
  uint x = b & 0xFFu;
  x |= x << 8u;
  return x | (x << 16u);
}

// Wave32 register-resident 128-point Walsh-Hadamard transform (4 floats/lane = 128 elements).
void had128_wave(inout vec4 v, uint lane) {
  float a0 = v.x + v.y, a1 = v.x - v.y;
  float a2 = v.z + v.w, a3 = v.z - v.w;
  v = vec4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
  [[unroll]] for (uint mask = 1u; mask <= 16u; mask <<= 1u) {
    bool hi = (lane & mask) != 0u;
    vec4 p4 = subgroupShuffleXor(v, mask);
    v = hi ? (p4 - v) : (v + p4);
  }
  v *= 0.08838834764831845; // 1 / sqrt(128)
}

// Wrap index i in [0, 2*words) to [0, words)
uint wrap_w(uint i, uint words) {
  return i >= words ? (i - words) : i;
}
