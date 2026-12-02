// A4 three-product support kernels (HIP, gfx1103):
//   prep_qs  - per weight row, 4-bit group sums of the SHI4 base codes
//   act_a4   - per activation row, Shifter's grouped A4 fit z ~ s*(16a + u)
//              plus 4-bit group sums of the fitted values (scale gs)
#include "hipmini.h"

DEV float wave_max(float v) {
  for (int o = 16; o; o >>= 1)
    v = __builtin_fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(
                               int(((tid_x() & 31) ^ o) << 2), __builtin_bit_cast(int, v))));
  return v;
}
DEV float wave_sum(float v) {
  for (int o = 16; o; o >>= 1)
    v += __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(int(((tid_x() & 31) ^ o) << 2),
                                                                __builtin_bit_cast(int, v)));
  return v;
}
DEV float round_even(float x) { return __builtin_rintf(x); } // default rounding: nearest even
// round-half-even(n / d) for d > 0, exact in integers (matches the shaders).
DEV int div_round_even(int n, int d) {
  int q = n / d, r = n - q * d;
  if (r < 0) { q -= 1; r += d; }
  if (2 * r > d || (2 * r == d && (q & 1) != 0)) q += 1;
  return q;
}
DEV int clamp7(float v) { return int(v < -7.f ? -7.f : v > 7.f ? 7.f : v); }

// ---------------------------------------------------------------- prep_qs
// codes [N][K/2] -> qs [N][K/16] (4-bit, symmetric [-7,7]) and wsc[N] with
// qsum_g ~ wsc * qs_g. One 256-thread workgroup per row.
struct QsArgs { const u8 *codes; u8 *qs; float *wsc; u32 N, K; };

extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(256, 256)))
void prep_qs(QsArgs p) {
  __shared__ float red[8];
  __shared__ int sums[512];
  const u32 row = bid_x(), tid = tid_x(), G = p.K / 8;
  const u32 *c = reinterpret_cast<const u32 *>(p.codes + u64(row) * (p.K / 2));
  float peak = 0;
  for (u32 g = tid; g < G; g += 256) {
    u32 w = c[g];
    int s = 0;
    for (u32 e = 0; e < 8; ++e) {
      int q = int((w >> (4 * e)) & 15u);
      s += q >= 8 ? q - 16 : q;
    }
    sums[g] = s;
    peak = __builtin_fmaxf(peak, __builtin_fabsf(float(s)));
  }
  peak = wave_max(peak);
  if ((tid & 31) == 0) red[tid >> 5] = peak;
  sync_threads();
  peak = red[0];
  for (u32 i = 1; i < 8; ++i) peak = __builtin_fmaxf(peak, red[i]);
  int ip = int(peak);
  float sc = ip > 0 ? float(ip) / 7.0f : 1.0f;
  auto q7 = [&](int v) { int t = ip > 0 ? div_round_even(7 * v, ip) : 0; return t < -7 ? -7 : t > 7 ? 7 : t; };
  for (u32 g2 = tid; g2 < G / 2; g2 += 256) {
    int a = q7(sums[2 * g2]), b = q7(sums[2 * g2 + 1]);
    p.qs[u64(row) * (p.K / 16) + g2] = u8((a & 15) | ((b & 15) << 4));
  }
  if (tid == 0) p.wsc[row] = sc;
}

// ---------------------------------------------------------------- act_a4
// Row id -> source row src = tok ? tok[id] : id, x = in + src*inStride.
// z = rotate(x) * scaleIn[row], row = sel ? map[sel[id]] : rowBase.
// Clipping factor c in {0.5,0.625,0.75,0.875,1} chosen by least squared
// reconstruction error; s = c*max|z|/119 (A = 16: 7*A + A/2 - 1).
// Per group, u in [-8,7] minimizing sum (z/s - 16a - u)^2 with
// a = clip(round_even((z/s - u)/16), -7, 7); ties keep the lowest u.
// zs = 4-bit group sums of 16a + u (scale gs, in z units: gs*zs ~ s*sum).
struct ActArgs {
  const float *in; const u32 *tok; const u32 *sel; const u32 *map;
  const u16 *signs; const u16 *scaleIn;
  u8 *a; u8 *u; u8 *zs; float *s; float *gs;
  u32 K, inStride, rowBase;
};

extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(256, 256)))
void act_a4(ActArgs p) {
  __shared__ float z[4096];
  __shared__ float red[8];
  __shared__ float best[5];
  const u32 id = bid_x(), tid = tid_x(), K = p.K, G = K / 8;
  const u32 src = p.tok ? p.tok[id] : id;
  const float *x = p.in + u64(src) * p.inStride;
  for (u32 k = tid; k < K; k += 256) z[k] = p.signs ? x[k] * bf16f(p.signs[k]) : x[k];
  sync_threads();
  if (p.signs) {
    for (u32 h = 1; h < 512; h <<= 1) {
      for (u32 j = tid; j < K / 2; j += 256) {
        u32 i = (j / h) * 2 * h + (j % h);
        float a = z[i], b = z[i + h];
        z[i] = a + b;
        z[i + h] = a - b;
      }
      sync_threads();
    }
  }
  u32 row = p.sel ? (p.map ? p.map[p.sel[id]] : p.sel[id]) : p.rowBase;
  const float norm = p.signs ? 0.044194173824159216f : 1.0f;
  float peak = 0;
  for (u32 k = tid; k < K; k += 256) {
    float v = z[k] * norm * bf16f(p.scaleIn[u64(row) * K + k]);
    z[k] = v;
    peak = __builtin_fmaxf(peak, __builtin_fabsf(v));
  }
  peak = wave_max(peak);
  if ((tid & 31) == 0) red[tid >> 5] = peak;
  sync_threads();
  peak = red[0];
  for (u32 i = 1; i < 8; ++i) peak = __builtin_fmaxf(peak, red[i]);
  sync_threads();

  // Fit one group at scale s: returns error, writes best (a codes, u).
  auto fit = [&](u32 g, float s, u32 &codes, int &ub) {
    float bestE = __builtin_inff();
    for (int u = -8; u <= 7; ++u) {
      float e = 0;
      u32 c = 0;
      for (u32 j = 0; j < 8; ++j) {
        float t = z[g * 8 + j] / s;
        int a = clamp7(round_even((t - float(u)) * 0.0625f));
        float d = t - float(16 * a + u);
        e += d * d;
        c |= (u32(a) & 15u) << (4 * j);
      }
      if (e < bestE) bestE = e, codes = c, ub = u;
    }
    return bestE * s * s;
  };
  const float clips[5] = {0.5f, 0.625f, 0.75f, 0.875f, 1.0f};
  float errs[5];
  for (u32 ci = 0; ci < 5; ++ci) {
    float s = __builtin_fmaxf(clips[ci] * peak / 119.0f, 1e-30f);
    float e = 0;
    for (u32 g = tid; g < G; g += 256) {
      u32 c;
      int ub;
      e += fit(g, s, c, ub);
    }
    e = wave_sum(e);
    if ((tid & 31) == 0) red[tid >> 5] = e;
    sync_threads();
    float t = 0;
    for (u32 i = 0; i < 8; ++i) t += red[i];
    errs[ci] = t;
    sync_threads();
  }
  u32 bc = 0;
  for (u32 ci = 1; ci < 5; ++ci) if (errs[ci] < errs[bc]) bc = ci;
  const float s = __builtin_fmaxf(clips[bc] * peak / 119.0f, 1e-30f);
  // Final codes and group sums (in units of s).
  float gpeak = 0;
  __shared__ int gsum[512];
  for (u32 g = tid; g < G; g += 256) {
    u32 c;
    int ub;
    fit(g, s, c, ub);
    reinterpret_cast<u32 *>(p.a + u64(id) * (K / 2))[g] = c;
    int sum = 0;
    for (u32 j = 0; j < 8; ++j) {
      int a = int((c >> (4 * j)) & 15u);
      sum += 16 * (a >= 8 ? a - 16 : a) + ub;
    }
    gsum[g] = sum;
    gpeak = __builtin_fmaxf(gpeak, __builtin_fabsf(float(sum)));
    // u nibbles: pack two groups per byte (written below after a barrier).
    z[g] = float(ub);
  }
  gpeak = wave_max(gpeak);
  if ((tid & 31) == 0) red[tid >> 5] = gpeak;
  sync_threads();
  gpeak = red[0];
  for (u32 i = 1; i < 8; ++i) gpeak = __builtin_fmaxf(gpeak, red[i]);
  int gp = int(gpeak);
  float gsu = gp > 0 ? float(gp) / 7.0f : 1.0f; // in units of s
  auto z7 = [&](int v) { int t = gp > 0 ? div_round_even(7 * v, gp) : 0; return t < -7 ? -7 : t > 7 ? 7 : t; };
  for (u32 g2 = tid; g2 < G / 2; g2 += 256) {
    int u0 = int(z[2 * g2]), u1 = int(z[2 * g2 + 1]);
    p.u[u64(id) * (K / 16) + g2] = u8((u0 & 15) | ((u1 & 15) << 4));
    int a = z7(gsum[2 * g2]), b = z7(gsum[2 * g2 + 1]);
    p.zs[u64(id) * (K / 16) + g2] = u8((a & 15) | ((b & 15) << 4));
  }
  if (tid == 0) {
    p.s[id] = s;
    p.gs[id] = gsu * s;
  }
}
