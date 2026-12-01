// SHI4-G8 weight fitting on the GPU: a port of shifter_quant.quantize()'s
// calibration-free CPU reference (python/shifter_quant/quantization.py) for
// the shi4-g8-v1 preset: operand P = clamp(16*q + r, -128, 127), q signed
// 4-bit per weight, r signed 4-bit per group of 8.
//
// A batch holds M matrices of N rows x K columns (e.g. the 256 experts of a
// layer). Host loop: rotate once, then for each of 5 passes fit_rows with the
// current per-matrix input scales ci, col_stats for the ci update, and keep
// the best pass per matrix.
#include "hipmini.h"

// ---------------------------------------------------------------- rotation
// Rows of W (BF16 or FP32 source) -> FP32 W*diag(signs) then normalized
// Sylvester H512 on each 512 block. One workgroup per row.
struct RotArgs {
  const u16 *src;    // BF16 [rows][K] (if srcF32 == 0)
  const float *srcF; // FP32 [rows][K] (if srcF32 != 0)
  const float *signs; // [K] +-1
  float *dst;         // [rows][K]
  u32 K, srcF32, rowOffset;
};

extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(256, 256)))
void rotate_rows(RotArgs p) {
  __shared__ float v[4096];
  const u32 row = bid_x() + p.rowOffset, tid = tid_x(), K = p.K;
  for (u32 k = tid; k < K; k += 256) {
    float w = p.srcF32 ? p.srcF[u64(row) * K + k] : bf16f(p.src[u64(row) * K + k]);
    v[k] = w * p.signs[k];
  }
  sync_threads();
  for (u32 h = 1; h < 512; h <<= 1) {
    for (u32 j = tid; j < K / 2; j += 256) {
      u32 i = (j / h) * 2 * h + (j % h);
      float a = v[i], b = v[i + h];
      v[i] = a + b;
      v[i + h] = a - b;
    }
    sync_threads();
  }
  const float norm = 0.044194173824159216f; // 1/sqrt(512)
  for (u32 k = tid; k < K; k += 256) p.dst[u64(row) * K + k] = v[k] * norm;
}

// ---------------------------------------------------------------- fitting
struct FitArgs {
  const float *w;   // rotated [M*N][K]
  const float *ci;  // [M][K] input-channel scales
  u32 *q;           // [M*N][K/8] packed codes (nibble e of group g at bit 4e)
  i8 *r;            // [M*N][K/8] group corrections
  float *co;        // [M*N] output scale
  float *loss;      // [M*N] row squared error
  u32 N, K, rowOffset;
};

DEV float bf16_round(float x) { // round-to-nearest-even to BF16, back to FP32
  u32 u = __builtin_bit_cast(u32, x);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return __builtin_bit_cast(float, u & 0xFFFF0000u);
}

DEV int clamp8(int v) { return v < -128 ? -128 : v > 127 ? 127 : v; }

// Nearest representable 16q + r (clamped to INT8), ties to the lower value;
// matches np.searchsorted over the state's sorted unique table.
DEV int nearest(float z, int r, int &qOut) {
  float t = (z - float(r)) * 0.0625f;
  int lo = int(__builtin_floorf(t));
  lo = lo < -8 ? -8 : lo > 7 ? 7 : lo;
  int hi = lo < 7 ? lo + 1 : 7;
  int plo = clamp8(16 * lo + r), phi = clamp8(16 * hi + r);
  bool takeLo = __builtin_fabsf(z - float(plo)) <= __builtin_fabsf(z - float(phi));
  qOut = takeLo ? lo : hi;
  return takeLo ? plo : phi;
}

extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(256, 256)))
void fit_rows(FitArgs p) {
  __shared__ float tg[4096];
  __shared__ float xs[4096];
  __shared__ float cs[4096];
  __shared__ float red[8];
  const u32 row = bid_x() + p.rowOffset, tid = tid_x(), K = p.K, G = K / 8;
  const u32 m = row / p.N;
  const float *w = p.w + u64(row) * K;
  const float *ci = p.ci + u64(m) * K;
  float peak = 0.0f;
  bool nonzero = false;
  for (u32 k = tid; k < K; k += 256) {
    float t = w[k], c = ci[k];
    tg[k] = t;
    cs[k] = c;
    float x = t / c;
    xs[k] = x;
    peak = __builtin_fmaxf(peak, __builtin_fabsf(x));
    nonzero |= t != 0.0f;
  }
  // Block reductions (max, any).
  for (u32 o = 16; o; o >>= 1) {
    peak = __builtin_fmaxf(peak, __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(
                                     int(((tid & 31) ^ o) << 2), __builtin_bit_cast(int, peak))));
  }
  if ((tid & 31) == 0) red[tid >> 5] = peak;
  sync_threads();
  peak = red[0];
  for (u32 i = 1; i < 8; ++i) peak = __builtin_fmaxf(peak, red[i]);
  sync_threads();
  int nz = __builtin_amdgcn_ballot_w32(nonzero) != 0;
  if ((tid & 31) == 0) red[tid >> 5] = float(nz);
  sync_threads();
  bool anyNonzero = false;
  for (u32 i = 0; i < 8; ++i) anyNonzero |= red[i] != 0.0f;
  sync_threads();
  peak = __builtin_fmaxf(peak, 1e-30f);

  // Each thread owns groups tid, tid+256 (K <= 4096 -> at most 2).
  u32 bestQ[2] = {0, 0};
  int bestR[2] = {0, 0};
  float bestScale = 1.0f, bestRow = __builtin_inff();
  const float extent = 128.0f; // max |P| over all states (-136 clamps to -128)
  for (u32 c = 0; c < 13; ++c) {
    float scale = bf16_round(__builtin_fmaxf(peak * ((1.0f - 0.04f * float(c)) / extent), 1e-30f));
    float rowPart = 0.0f;
    u32 candQ[2] = {0, 0};
    int candR[2] = {0, 0};
    for (u32 gi = 0; gi < 2; ++gi) {
      u32 g = tid + gi * 256;
      if (g >= G) break;
      float bestG = __builtin_inff();
      for (int r = -8; r <= 7; ++r) {
        float l = 0.0f;
        u32 codes = 0;
        for (u32 e = 0; e < 8; ++e) {
          u32 k = g * 8 + e;
          float z = xs[k] / scale;
          int q;
          int pv = nearest(z, r, q);
          float d = tg[k] - float(pv) * scale * cs[k];
          l += d * d;
          codes |= (u32(q) & 15u) << (4 * e);
        }
        if (l < bestG) bestG = l, candQ[gi] = codes, candR[gi] = r;
      }
      rowPart += bestG;
    }
    // Row loss: block sum.
    for (u32 o = 16; o; o >>= 1)
      rowPart += __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(
                                               int(((tid & 31) ^ o) << 2), __builtin_bit_cast(int, rowPart)));
    if ((tid & 31) == 0) red[tid >> 5] = rowPart;
    sync_threads();
    float rowLoss = 0.0f;
    for (u32 i = 0; i < 8; ++i) rowLoss += red[i];
    sync_threads();
    if (rowLoss < bestRow) {
      bestRow = rowLoss;
      bestScale = scale;
      bestQ[0] = candQ[0], bestQ[1] = candQ[1];
      bestR[0] = candR[0], bestR[1] = candR[1];
    }
  }
  if (!anyNonzero) {
    bestQ[0] = bestQ[1] = 0;
    bestR[0] = bestR[1] = 0;
    bestScale = 1.0f;
    bestRow = 0.0f;
  }
  for (u32 gi = 0; gi < 2; ++gi) {
    u32 g = tid + gi * 256;
    if (g >= G) break;
    p.q[u64(row) * G + g] = bestQ[gi];
    p.r[u64(row) * G + g] = i8(bestR[gi]);
  }
  if (tid == 0) {
    p.co[row] = bestScale;
    p.loss[row] = bestRow;
  }
}

// Per-matrix, per-column sums for the input-scale update:
//   num[m][k] = sum_rows w * p,  den[m][k] = sum_rows p^2,  p = P * co.
// One thread per (matrix, column); double accumulation as the reference.
struct StatArgs {
  const float *w;
  const u32 *q;
  const i8 *r;
  const float *co;
  double *num, *den;
  u32 N, K, M, idxOffset;
};

extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(256, 256)))
void col_stats(StatArgs p) {
  const u32 idx = bid_x() * 256 + tid_x() + p.idxOffset;
  if (idx >= p.M * p.K) return;
  const u32 m = idx / p.K, k = idx % p.K, G = p.K / 8;
  double num = 0, den = 0;
  for (u32 n = 0; n < p.N; ++n) {
    u64 row = u64(m) * p.N + n;
    int qv = int((p.q[row * G + k / 8] >> (4 * (k % 8))) & 15u);
    qv = qv >= 8 ? qv - 16 : qv;
    int P = clamp8(16 * qv + int(p.r[row * G + k / 8]));
    float pv = float(P) * p.co[row];
    num += double(p.w[row * p.K + k]) * double(pv);
    den += double(pv) * double(pv);
  }
  p.num[idx] = num;
  p.den[idx] = den;
}
