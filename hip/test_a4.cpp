// Checks the A4 three-product pipeline on random SHI4 weights:
//   prep_qs, act_a4 against CPU reimplementations, gemm_a4_3p against the
//   three-product formula on the GPU's own operands (exact up to FP32
//   epilogue rounding), and the A4 approximation error against the exact
//   product with the stored operands P = clamp(16q + r).
//   test_a4 build/hip/a4.hsaco build/hip/gemm.hsaco
#include "../src/hsa_rt.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

struct QsArgs { const void *codes; void *qs; float *wsc; uint32_t N, K; };
struct ActArgs {
  const float *in; const uint32_t *tok, *sel, *map; const uint16_t *signs, *scaleIn;
  uint8_t *a, *u, *zs; float *s, *gs; uint32_t K, inStride, rowBase;
};
struct A4Args {
  const void *wq, *wr, *wqs; const float *wsc; const uint16_t *so; const void *aa, *au, *az; const float *s, *gs;
  float *y; uint32_t N, K, T, ldy; const uint32_t *cnt, *off; uint32_t rowBase, yCol;
};

static int nib(const uint8_t *v, size_t i) {
  int x = (v[i / 2] >> (4 * (i % 2))) & 15;
  return x >= 8 ? x - 16 : x;
}
static uint16_t bf(float f) { uint32_t u; std::memcpy(&u, &f, 4); return uint16_t((u + 0x7FFF + ((u >> 16) & 1)) >> 16); }
static float fb(uint16_t h) { uint32_t u = uint32_t(h) << 16; float f; std::memcpy(&f, &u, 4); return f; }

template <class T> static T *up(hrt::Runtime &rt, const std::vector<T> &v) {
  T *d = static_cast<T *>(rt.alloc_device(v.size() * sizeof(T) + 256));
  rt.copy(d, v.data(), v.size() * sizeof(T));
  return d;
}
template <class T> static std::vector<T> down(hrt::Runtime &rt, const T *d, size_t n) {
  std::vector<T> v(n);
  rt.copy(v.data(), d, n * sizeof(T));
  return v;
}

int main(int argc, char **argv) {
  hrt::Runtime rt;
  rt.load(argc > 1 ? argv[1] : "build/hip/a4.hsaco");
  rt.load(argc > 2 ? argv[2] : "build/hip/gemm.hsaco");
  const uint32_t N = 256, K = 2048, T = 64;
  std::mt19937_64 rng(11);
  std::normal_distribution<float> nd(0, 1);
  std::vector<uint8_t> codes(size_t(N) * K / 2), corr(size_t(N) * K / 16);
  for (auto &b : codes) b = uint8_t(rng());
  for (auto &b : corr) b = uint8_t(rng());
  std::vector<float> so(N, 1.0f), x(size_t(T) * K);
  for (auto &v : x) v = nd(rng) * (rng() % 50 == 0 ? 8.f : 1.f); // a few outliers
  std::vector<uint16_t> signs(K), sin(K);
  for (auto &s : signs) s = bf((rng() & 1) ? 1.f : -1.f);
  for (auto &s : sin) s = bf(0.5f + float(rng() % 1000) / 1000.f);

  // --- prep_qs
  uint8_t *dCodes = up(rt, codes), *dCorr = up(rt, corr);
  uint8_t *dQs = static_cast<uint8_t *>(rt.alloc_device(N * K / 16));
  float *dWsc = static_cast<float *>(rt.alloc_device(N * 4));
  QsArgs qa{dCodes, dQs, dWsc, N, K};
  rt.dispatch(rt.kernel("prep_qs"), &qa, sizeof qa, N, 1, 1, 256);
  auto qs = down(rt, dQs, N * K / 16);
  auto wsc = down(rt, dWsc, N);
  int qsBad = 0;
  for (uint32_t n = 0; n < N; ++n) {
    std::vector<int> sums(K / 8);
    int peak = 0;
    for (uint32_t g = 0; g < K / 8; ++g) {
      for (uint32_t e = 0; e < 8; ++e) sums[g] += nib(codes.data(), size_t(n) * K + g * 8 + e);
      peak = std::max(peak, std::abs(sums[g]));
    }
    float sc = peak ? float(peak) / 7.f : 1.f;
    qsBad += sc != wsc[n];
    auto dre = [](int num, int den) { int q = num / den, r = num - q * den; if (r < 0) { q -= 1; r += den; } if (2 * r > den || (2 * r == den && (q & 1))) q += 1; return q; };
    for (uint32_t g = 0; g < K / 8; ++g)
      qsBad += (peak ? std::clamp(dre(7 * sums[g], peak), -7, 7) : 0) != nib(qs.data(), size_t(n) * K / 8 + g);
  }
  std::printf("prep_qs: %d mismatches\n", qsBad);

  // --- act_a4
  float *dX = up(rt, x);
  uint16_t *dSg = up(rt, signs), *dSin = up(rt, sin);
  uint8_t *dA = static_cast<uint8_t *>(rt.alloc_device(T * K / 2)), *dU = static_cast<uint8_t *>(rt.alloc_device(T * K / 16)),
          *dZ = static_cast<uint8_t *>(rt.alloc_device(T * K / 16));
  float *dS = static_cast<float *>(rt.alloc_device(T * 4)), *dGs = static_cast<float *>(rt.alloc_device(T * 4));
  ActArgs aa{dX, nullptr, nullptr, nullptr, dSg, dSin, dA, dU, dZ, dS, dGs, K, K, 0};
  rt.dispatch(rt.kernel("act_a4"), &aa, sizeof aa, T, 1, 1, 256);
  auto A = down(rt, dA, T * K / 2), U = down(rt, dU, T * K / 16), Z = down(rt, dZ, T * K / 16);
  auto S = down(rt, dS, T), GS = down(rt, dGs, T);
  // CPU: rotate, scale, then same fit.
  std::vector<double> zf(size_t(T) * K);
  int actBad = 0;
  double fitErr = 0, fitNorm = 0;
  for (uint32_t t = 0; t < T; ++t) {
    std::vector<float> v(K);
    for (uint32_t k = 0; k < K; ++k) v[k] = x[size_t(t) * K + k] * fb(signs[k]);
    for (uint32_t b = 0; b < K; b += 512)
      for (uint32_t h = 1; h < 512; h <<= 1)
        for (uint32_t i = b; i < b + 512; ++i)
          if (!((i - b) & h)) { float p = v[i], q = v[i + h]; v[i] = p + q; v[i + h] = p - q; }
    float peak = 0;
    for (uint32_t k = 0; k < K; ++k) {
      v[k] = v[k] * 0.044194173824159216f * fb(sin[k]);
      zf[size_t(t) * K + k] = v[k];
      peak = std::max(peak, std::fabs(v[k]));
    }
    const float clips[5] = {0.5f, 0.625f, 0.75f, 0.875f, 1.0f};
    double bestE = INFINITY;
    float bestS = 0;
    for (float c : clips) {
      float s = std::max(c * peak / 119.f, 1e-30f);
      double e = 0;
      for (uint32_t g = 0; g < K / 8; ++g) {
        float be = INFINITY;
        for (int u = -8; u <= 7; ++u) {
          float ee = 0;
          for (uint32_t j = 0; j < 8; ++j) {
            float tt = v[g * 8 + j] / s;
            int a = std::clamp(int(std::nearbyint((tt - float(u)) * 0.0625f)), -7, 7);
            float d = tt - float(16 * a + u);
            ee += d * d;
          }
          be = std::min(be, ee);
        }
        e += double(be) * s * s;
      }
      if (e < bestE) bestE = e, bestS = s;
    }
    actBad += bestS != S[t];
    for (uint32_t k = 0; k < K; ++k) {
      double zh = double(S[t]) * (16 * nib(A.data(), size_t(t) * K + k) + nib(U.data(), size_t(t) * K / 8 + k / 8));
      fitErr += (zh - v[k]) * (zh - v[k]);
      fitNorm += double(v[k]) * v[k];
    }
  }
  std::printf("act_a4: %d/%u token scales differ from the CPU fit; activation fit error %.3f%%\n", actBad, T,
              100 * std::sqrt(fitErr / fitNorm));

  // --- gemm_a4_3p
  float *dY = static_cast<float *>(rt.alloc_device(size_t(T) * N * 4));
  std::vector<uint16_t> so16(N, 0x3F80); // 1.0
  uint16_t *dSo = up(rt, so16);
  A4Args ga{dCodes, dCorr, dQs, dWsc, dSo, dA, dU, dZ, dS, dGs, dY, N, K, T, N, nullptr, nullptr, 0, 0};
  rt.dispatch(rt.kernel("gemm_a4_3p"), &ga, sizeof ga, N / 128, (T + 63) / 64, 1, 256);
  auto Y = down(rt, dY, size_t(T) * N);
  double dev2 = 0, ref2 = 0, aErr = 0, aNorm = 0, a8Err = 0;
  for (uint32_t t = 0; t < T; ++t)
    for (uint32_t n = 0; n < N; ++n) {
      long d1 = 0, d2 = 0, d3 = 0;
      double exact = 0, a8 = 0;
      float zmax = 0;
      for (uint32_t k = 0; k < K; ++k) zmax = std::max(zmax, float(std::fabs(zf[size_t(t) * K + k])));
      float s8 = zmax / 127.f;
      for (uint32_t k = 0; k < K; ++k) {
        int q = nib(codes.data(), size_t(n) * K + k), r = nib(corr.data(), size_t(n) * K / 8 + k / 8);
        d1 += long(q) * nib(A.data(), size_t(t) * K + k);
        int P = std::clamp(16 * q + r, -128, 127);
        exact += P * zf[size_t(t) * K + k];
        a8 += P * double(s8) * std::nearbyint(zf[size_t(t) * K + k] / s8);
      }
      for (uint32_t g = 0; g < K / 8; ++g) {
        d2 += long(nib(qs.data(), size_t(n) * K / 8 + g)) * nib(U.data(), size_t(t) * K / 8 + g);
        d3 += long(nib(corr.data(), size_t(n) * K / 8 + g)) * nib(Z.data(), size_t(t) * K / 8 + g);
      }
      double f = 256.0 * S[t] * d1 + 16.0 * S[t] * wsc[n] * d2 + double(GS[t]) * d3;
      dev2 += (Y[size_t(t) * N + n] - f) * (Y[size_t(t) * N + n] - f);
      ref2 += f * f;
      aErr += (f - exact) * (f - exact);
      a8Err += (a8 - exact) * (a8 - exact);
      aNorm += exact * exact;
    }
  double worst = std::sqrt(dev2 / ref2);
  std::printf("gemm_a4_3p: deviation from the three-product formula %.1e (relative RMS)\n", worst);
  std::printf("output error vs exact product: A4-3P %.2f%%, A8 (absmax) %.2f%%\n", 100 * std::sqrt(aErr / aNorm),
              100 * std::sqrt(a8Err / aNorm));
  bool ok = qsBad == 0 && actBad == 0 && worst < 1e-5;
  std::printf("%s\n", ok ? "A4 PIPELINE CORRECT" : "A4 PIPELINE MISMATCH");
  return ok ? 0 : 1;
}
