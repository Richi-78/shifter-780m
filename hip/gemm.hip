// Prefill GEMMs on native gfx1103 WMMA (HIP, wave32).
//
// gemm_a4_3p: SHI4-G8 weights with A4 activations, Shifter's three-product
// profile (compute-profiles.md), with the full signed INT4 range:
//   W[n,k] = 16*q + r_g            (q, r signed 4-bit; r shared by 8 weights)
//   z[t,k] ~ s_t * (16*a + u_g)    (a, u signed 4-bit; u shared by 8 inputs)
//   y[t,n] = so[n] * ( 256*s_t*dot(q, a)                    K products
//                    + 16*s_t*wsc[n]*dot(qs, u)             K/8 products
//                    + gs_t*dot(r, zs) )                    K/8 products
// qs = 4-bit group sums of q (row scale wsc), zs = 4-bit group sums of the
// fitted activations (token scale gs). All three are v_wmma_..._iu4.
//
// gemm_a8_i8: INT8 weights x INT8 activations, same tiling, v_wmma_..._iu8:
//   y[t,n] = so[n] * s_t * dot(w, x)
//
// Tile: 128 weight rows x 64 tokens per 256-thread workgroup; wave w owns rows
// (w%4)*32 + [0,32) and tokens (w/4)*32 + [0,32) as 2x2 16x16 accumulators.
// K advances per stage through shared memory (INT4: 128, INT8: 64), next stage
// prefetched into registers (INT4). N % 128 == 0, K % 128 == 0;
// tokens past T are computed on clamped rows and not stored.
#include "hipmini.h"

struct A4Args {
  const u8 *wq;   // [N][K/2]   base codes, nibble k at bit 4*(k%2)
  const u8 *wr;   // [N][K/16]  group corrections (K/8 nibbles)
  const u8 *wqs;  // [N][K/16]  4-bit group sums of q
  const float *wsc;             // [N] group-sum scales (prep_qs)
  const u16 *so;                // [N] BF16 output scales
  const u8 *aa;   // [T][K/2]   activation codes
  const u8 *au;   // [T][K/16]  activation group corrections
  const u8 *az;   // [T][K/16]  4-bit group sums of the fitted activations
  const float *s, *gs;          // [T]
  float *y;       // [T or records][ldy]
  u32 N, K, T, ldy;
  // Engine addressing: weight rows rowBase + n (dense) written at column
  // yCol + n; expert mode (cnt != 0): workgroup z = expert, its activation
  // rows are records off[e] .. off[e]+cnt[e]-1 (also the output rows) and its
  // weight rows e*N + n.
  const u32 *cnt, *off;
  u32 rowBase, yCol;
};

struct A8Args {
  const i8 *w;    // [N][K]
  const float *so;
  const i8 *x;    // [T][K]
  const float *s;
  float *y;
  u32 N, K, T, ldy;
};

// 4-bit operand tiles: 32 bytes (64 K) per row, rows padded to 40 bytes.
constexpr u32 S4 = 40;
// 8-bit operand tiles: 64 bytes per row, padded to 72.
constexpr u32 S8 = 72;

DEV v2i ld2(const u8 *p) { return *reinterpret_cast<const v2i *>(p); }
DEV v4i ld4(const u8 *p) { return *reinterpret_cast<const v4i *>(p); }
DEV v2i ldg2(const u8 *p) { return *reinterpret_cast<const v2i *>(p); }

extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemm_a4_3p(A4Args p) {
  // 128 K (64 bytes) per stage, next stage prefetched into registers.
  constexpr u32 SA = 72;
  __shared__ __attribute__((aligned(16))) u8 Ws[128 * SA];
  __shared__ __attribute__((aligned(16))) u8 As[64 * SA];
  const u32 tid = tid_x(), lane = tid & 31, wave = tid >> 5;
  const u32 n0 = bid_x() * 128, t0 = bid_y() * 64;
  const u32 wn = (wave & 3) * 32, wt = (wave >> 2) * 32;
  const u32 r16 = lane & 15;
  u32 count = p.T, base = 0;
  u64 wrow0 = p.rowBase;
  if (p.cnt) {
    count = p.cnt[bid_z()];
    base = p.off[bid_z()];
    wrow0 = u64(bid_z()) * p.N;
  }
  if (t0 >= count) return;
  // Clamped activation row for local token t (records are contiguous).
  auto arow = [&](u32 t) { return base + (t0 + t < count ? t0 + t : count - 1); };

  v8i d1[2][2] = {}, d2[2][2] = {}, d3[2][2] = {};
  // Loader roles: weights 128 rows x 64 B = 2 x 16 B per thread (rows tid/4
  // and tid/4 + 64); activations 64 tokens x 64 B = 1 x 16 B per thread.
  const u32 lr = tid >> 2, lq = tid & 3;
  const u8 *w0 = p.wq + (wrow0 + n0 + lr) * (p.K / 2) + lq * 16;
  const u8 *w1 = w0 + u64(64) * (p.K / 2);
  const u8 *as = p.aa + u64(arow(lr)) * (p.K / 2) + lq * 16;

  v4i nw0 = *reinterpret_cast<const v4i *>(w0), nw1 = *reinterpret_cast<const v4i *>(w1);
  v4i na = *reinterpret_cast<const v4i *>(as);
  for (u32 k0 = 0; k0 < p.K; k0 += 128) {
    sync_threads();
    *reinterpret_cast<v4i *>(&Ws[lr * SA + lq * 16]) = nw0;
    *reinterpret_cast<v4i *>(&Ws[(lr + 64) * SA + lq * 16]) = nw1;
    *reinterpret_cast<v4i *>(&As[lr * SA + lq * 16]) = na;
    sync_threads();
    if (k0 + 128 < p.K) {
      u32 o = (k0 + 128) / 2;
      nw0 = *reinterpret_cast<const v4i *>(w0 + o);
      nw1 = *reinterpret_cast<const v4i *>(w1 + o);
      na = *reinterpret_cast<const v4i *>(as + o);
    }
#pragma unroll
    for (u32 kk = 0; kk < 64; kk += 8) { // 8 bytes = 16 K per step
      v2i b0 = ld2(&Ws[(wn + r16) * SA + kk]);
      v2i b1 = ld2(&Ws[(wn + 16 + r16) * SA + kk]);
      v2i a0 = ld2(&As[(wt + r16) * SA + kk]);
      v2i a1 = ld2(&As[(wt + 16 + r16) * SA + kk]);
      d1[0][0] = wmma4(a0, b0, d1[0][0]);
      d1[0][1] = wmma4(a0, b1, d1[0][1]);
      d1[1][0] = wmma4(a1, b0, d1[1][0]);
      d1[1][1] = wmma4(a1, b1, d1[1][1]);
    }
  }

  // Correction products over K/8 groups, operands straight from memory.
  const u32 G2 = p.K / 16; // bytes per row of a group plane
  const u32 tr0 = arow(wt + r16), tr1 = arow(wt + 16 + r16);
  const u64 nr0 = wrow0 + n0 + wn + r16, nr1 = nr0 + 16;
  for (u32 g = 0; g < G2; g += 8) {
    v2i qs0 = ldg2(p.wqs + nr0 * G2 + g), qs1 = ldg2(p.wqs + nr1 * G2 + g);
    v2i rr0 = ldg2(p.wr + nr0 * G2 + g), rr1 = ldg2(p.wr + nr1 * G2 + g);
    v2i u0 = ldg2(p.au + u64(tr0) * G2 + g), u1 = ldg2(p.au + u64(tr1) * G2 + g);
    v2i z0 = ldg2(p.az + u64(tr0) * G2 + g), z1 = ldg2(p.az + u64(tr1) * G2 + g);
    d2[0][0] = wmma4(u0, qs0, d2[0][0]);
    d2[0][1] = wmma4(u0, qs1, d2[0][1]);
    d2[1][0] = wmma4(u1, qs0, d2[1][0]);
    d2[1][1] = wmma4(u1, qs1, d2[1][1]);
    d3[0][0] = wmma4(z0, rr0, d3[0][0]);
    d3[0][1] = wmma4(z0, rr1, d3[0][1]);
    d3[1][0] = wmma4(z1, rr0, d3[1][0]);
    d3[1][1] = wmma4(z1, rr1, d3[1][1]);
  }

#pragma unroll
  for (u32 i = 0; i < 2; ++i)
#pragma unroll
    for (u32 j = 0; j < 2; ++j) {
      u32 n = n0 + wn + j * 16 + r16;
      u64 wr = wrow0 + n;
      float so = bf16f(p.so[wr]), wsc = p.wsc[wr];
#pragma unroll
      for (u32 e = 0; e < 8; ++e) {
        u32 t = wt + i * 16 + 2 * e + (lane >> 4);
        if (t0 + t < count && n < p.N) {
          u32 rec = base + t0 + t;
          float st = p.s[rec];
          float v = 256.0f * st * float(d1[i][j][e]) + 16.0f * st * wsc * float(d2[i][j][e]) +
                    p.gs[rec] * float(d3[i][j][e]);
          p.y[u64(rec) * p.ldy + p.yCol + n] = so * v;
        }
      }
    }
}

extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemm_a8_i8(A8Args p) {
  __shared__ __attribute__((aligned(16))) u8 Ws[128 * S8];
  __shared__ __attribute__((aligned(16))) u8 As[64 * S8];
  const u32 tid = tid_x(), lane = tid & 31, wave = tid >> 5;
  const u32 n0 = bid_x() * 128, t0 = bid_y() * 64;
  const u32 wn = (wave & 3) * 32, wt = (wave >> 2) * 32;
  const u32 r16 = lane & 15;
  v8i d[2][2] = {};
  // Weights: 128 rows x 64 bytes = 512 x 16 B (2 per thread); tokens: 256 x 16 B.
  const u32 lr = tid >> 2, lq = tid & 3; // row/token (0..63), quarter
  const u32 tok = t0 + lr < p.T ? t0 + lr : p.T - 1;
  const u8 *w0 = reinterpret_cast<const u8 *>(p.w) + u64(n0 + lr) * p.K + lq * 16;
  const u8 *w1 = w0 + u64(64) * p.K;
  const u8 *xs = reinterpret_cast<const u8 *>(p.x) + u64(tok) * p.K + lq * 16;
  v4i na = *reinterpret_cast<const v4i *>(w0), nb = *reinterpret_cast<const v4i *>(w1);
  v4i nc = *reinterpret_cast<const v4i *>(xs);
  for (u32 k0 = 0; k0 < p.K; k0 += 64) {
    sync_threads();
    *reinterpret_cast<v4i *>(&Ws[lr * S8 + lq * 16]) = na;
    *reinterpret_cast<v4i *>(&Ws[(lr + 64) * S8 + lq * 16]) = nb;
    *reinterpret_cast<v4i *>(&As[lr * S8 + lq * 16]) = nc;
    sync_threads();
    if (k0 + 64 < p.K) {
      na = *reinterpret_cast<const v4i *>(w0 + k0 + 64);
      nb = *reinterpret_cast<const v4i *>(w1 + k0 + 64);
      nc = *reinterpret_cast<const v4i *>(xs + k0 + 64);
    }
#pragma unroll
    for (u32 kk = 0; kk < 64; kk += 16) {
      v4i b0 = ld4(&Ws[(wn + r16) * S8 + kk]);
      v4i b1 = ld4(&Ws[(wn + 16 + r16) * S8 + kk]);
      v4i a0 = ld4(&As[(wt + r16) * S8 + kk]);
      v4i a1 = ld4(&As[(wt + 16 + r16) * S8 + kk]);
      d[0][0] = wmma8(a0, b0, d[0][0]);
      d[0][1] = wmma8(a0, b1, d[0][1]);
      d[1][0] = wmma8(a1, b0, d[1][0]);
      d[1][1] = wmma8(a1, b1, d[1][1]);
    }
  }
#pragma unroll
  for (u32 i = 0; i < 2; ++i)
#pragma unroll
    for (u32 j = 0; j < 2; ++j) {
      u32 n = n0 + wn + j * 16 + r16;
      float so = p.so[n];
#pragma unroll
      for (u32 e = 0; e < 8; ++e) {
        u32 t = t0 + wt + i * 16 + 2 * e + (lane >> 4);
        if (t < p.T) p.y[u64(t) * p.ldy + n] = so * p.s[t] * float(d[i][j][e]);
      }
    }
}
