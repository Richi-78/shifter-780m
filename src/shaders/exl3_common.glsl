// Shared EXL3 mul1 trellis decoding & H128 helpers for pure-Vulkan RDNA3 shaders.
#include "common.glsl"

// Exact mul1 constants from exllamav3 codebook.cuh:
//   k_inv = half(0x1eee) = 1774 / 262144 = 0.00676727294921875
//   k_bias = half(0xc931) = -10.3828125
const float MUL1_K_INV  = 0.00676727294921875;
const float MUL1_K_BIAS = -10.3828125;
// Exact scale for INT8-quantized mul1 weights: q = (byte_sum - 509) >> 2 in [-128, 127]
const float MUL1_I8_SCALE = 4.0 * 0.00676727294921875;
// Tiny mean bias correction for INT8-quantized mul1 weights:
//   exact weight = K_INV * (byte_sum - 510.268310546875)
//   4 * q        = byte_sum - 510.5 (average over 4 bins) -> residual +0.231689453125 * K_INV
const float MUL1_I8_BIAS = 0.231689453125 * 0.00676727294921875;

uint mul1_hash(uint w) {
  return (w & 0xFFFFu) * 0x83DCD12Du;
}

uint decode_mul1_i8_byte(uint w) {
  uint p = mul1_hash(w);
  int s = int(dotPacked4x8EXT(p, 0x01010101u)) - 509;
  return uint(s >> 2) & 0xFFu;
}

// Unsigned [0..255] equivalent of decode_mul1_i8_byte (XOR packed uint with 0x80808080u to get signed int8).
// Folds +3u into v_dot4_u32_u8 and eliminates per-byte -509 and & 0xFFu masks!
uint decode_mul1_u8_byte(uint w) {
  uint p = mul1_hash(w);
  return (dotPacked4x8EXT(p, 0x01010101u) + 3u) >> 2u;
}

// Pack 4 EXL3 mul1 weights into 1 signed-INT8-quad word (identical 8-bit codebook to exl3_gemm.comp!).
// Eliminates splat_u8 and cuts dp4a count 4x per token!
int decode_mul1_i8_quad(uint w0, uint w1, uint w2, uint w3) {
  uint b0 = decode_mul1_u8_byte(w0);
  uint b1 = decode_mul1_u8_byte(w1);
  uint b2 = decode_mul1_u8_byte(w2);
  uint b3 = decode_mul1_u8_byte(w3);
  return int((b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u)) ^ 0x80808080u);
}

uint splat_u8(uint b) {
  uint x = b & 0xFFu;
  x |= x << 8u;
  return x | (x << 16u);
}

uint wrap_w(uint i, uint words) {
  return i >= words ? (i - words) : i;
}

// Wave32 register-resident normalized 128-point Walsh-Hadamard transform (4 floats/lane = 128).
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

// Compact EXL3 quantized activation record (fits inside Rec4k = 4608 B for K <= 2048):
//   [0..3]     float q1
//   [4..7]     float q2
//   [8..11]    float sumTot = q1 * sum(a1) + q2 * sum(a2)
//   [12..15]   uint  pad
//   [16..16+K) int8  a1[K]
//   [16+K..)   int8  a2[K] (residual INT8 when RESIDUAL == 1)
const uint EXL3_A1_OFF = 16u;
