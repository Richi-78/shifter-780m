// Correctness and throughput of the native prefill GEMMs (hip/gemm.hip) at
// the engine's projection shapes: random operands over the full signed INT4 /
// INT8 ranges, 4096 sampled outputs checked against exact CPU integer sums.
//   bench_gemm build/hip/gemm.hsaco
#include "../src/hsa_rt.hpp"

#include <cmath>
#include <cstring>
#include <cstdio>
#include <random>
#include <vector>

struct A4Args {
  const void *wq, *wr, *wqs;
  const float *wsc; const uint16_t *so;
  const void *aa, *au, *az;
  const float *s, *gs;
  float *y;
  uint32_t N, K, T, ldy;
  const uint32_t *cnt, *off;
  uint32_t rowBase, yCol;
};
struct A8Args {
  const void *w;
  const float *so;
  const void *x;
  const float *s;
  float *y;
  uint32_t N, K, T, ldy;
};

static int nib(const std::vector<uint8_t> &v, size_t i) {
  int x = (v[i / 2] >> (4 * (i % 2))) & 15;
  return x >= 8 ? x - 16 : x;
}

template <class T> static T *upload(hrt::Runtime &rt, const std::vector<T> &v) {
  T *d = static_cast<T *>(rt.alloc_device(v.size() * sizeof(T) + 256));
  rt.copy(d, v.data(), v.size() * sizeof(T));
  return d;
}

int main(int argc, char **argv) {
  hrt::Runtime rt;
  rt.load(argc > 1 ? argv[1] : "build/hip/gemm.hsaco");
  std::printf("%s, %u CUs\n", rt.name().c_str(), rt.compute_units());
  std::mt19937_64 rng(7);
  auto bytes = [&](size_t n) {
    std::vector<uint8_t> v(n);
    for (auto &b : v) b = uint8_t(rng());
    return v;
  };
  auto floats = [&](size_t n, float lo, float hi) {
    std::uniform_real_distribution<float> d(lo, hi);
    std::vector<float> v(n);
    for (auto &x : v) x = d(rng);
    return v;
  };
  struct Shape { const char *name; uint32_t N, K; };
  const uint32_t T = 1024;
  bool allOk = true;
  for (Shape sh : {Shape{"gdn.in 12288x2048", 12288, 2048}, Shape{"gdn.out 2048x4096", 2048, 4096},
                   Shape{"attn.in 9216x2048", 9216, 2048}, Shape{"expert gu 1024x2048", 1024, 2048}}) {
    const uint32_t N = sh.N, K = sh.K;
    // INT4 three-product operands.
    auto wq = bytes(size_t(N) * K / 2), wr = bytes(size_t(N) * K / 16), wqs = bytes(size_t(N) * K / 16);
    auto aa = bytes(size_t(T) * K / 2), au = bytes(size_t(T) * K / 16), az = bytes(size_t(T) * K / 16);
    auto wsc = floats(N, 0.5f, 2.f), so = floats(N, 1e-3f, 2e-3f), s = floats(T, 0.01f, 0.02f),
         gs = floats(T, 0.1f, 0.2f);
    float *y4 = static_cast<float *>(rt.alloc_device(size_t(T) * N * 4));
    std::vector<uint16_t> so16(N);
    for (uint32_t i = 0; i < N; ++i) { uint32_t u; std::memcpy(&u, &so[i], 4); so16[i] = uint16_t(u >> 16); so[i] = 0; std::memcpy(&so[i], &(u &= 0xFFFF0000u), 4); }
    A4Args a4{upload(rt, wq), upload(rt, wr), upload(rt, wqs), upload(rt, wsc), upload(rt, so16),
              upload(rt, aa), upload(rt, au), upload(rt, az), upload(rt, s), upload(rt, gs),
              y4, N, K, T, N, nullptr, nullptr, 0, 0};
    // INT8 operands.
    auto w8 = bytes(size_t(N) * K), x8 = bytes(size_t(T) * K);
    float *y8 = static_cast<float *>(rt.alloc_device(size_t(T) * N * 4));
    A8Args a8{upload(rt, w8), upload(rt, so), upload(rt, x8), a4.s, y8, N, K, T, N};

    auto &k4 = rt.kernel("gemm_a4_3p");
    auto &k8 = rt.kernel("gemm_a8_i8");
    double best4 = 1e9, best8 = 1e9;
    for (int r = 0; r < 6; ++r) {
      best4 = std::min(best4, rt.dispatch(k4, &a4, sizeof a4, N / 128, (T + 63) / 64, 1, 256));
      best8 = std::min(best8, rt.dispatch(k8, &a8, sizeof a8, N / 128, (T + 63) / 64, 1, 256));
    }
    std::vector<float> h4(size_t(T) * N), h8(size_t(T) * N);
    rt.copy(h4.data(), y4, h4.size() * 4);
    rt.copy(h8.data(), y8, h8.size() * 4);
    int bad4 = 0, bad8 = 0;
    double worst4 = 0, worst8 = 0;
    for (int i = 0; i < 4096; ++i) {
      uint32_t t = uint32_t(rng() % T), n = uint32_t(rng() % N);
      long d1 = 0, d2 = 0, d3 = 0, d8 = 0;
      for (uint32_t k = 0; k < K; ++k) {
        d1 += long(nib(wq, size_t(n) * K + k)) * nib(aa, size_t(t) * K + k);
        d8 += long(int8_t(w8[size_t(n) * K + k])) * int8_t(x8[size_t(t) * K + k]);
      }
      for (uint32_t g = 0; g < K / 8; ++g) {
        d2 += long(nib(wqs, size_t(n) * K / 8 + g)) * nib(au, size_t(t) * K / 8 + g);
        d3 += long(nib(wr, size_t(n) * K / 8 + g)) * nib(az, size_t(t) * K / 8 + g);
      }
      double e4 = so[n] * (256.0 * s[t] * d1 + 16.0 * s[t] * wsc[n] * d2 + double(gs[t]) * d3);
      double e8 = double(so[n]) * s[t] * d8;
      double r4 = std::fabs(h4[size_t(t) * N + n] - e4) / std::max(1e-6, std::fabs(e4));
      double r8 = std::fabs(h8[size_t(t) * N + n] - e8) / std::max(1e-6, std::fabs(e8));
      worst4 = std::max(worst4, r4), worst8 = std::max(worst8, r8);
      bad4 += r4 > 1e-4, bad8 += r8 > 1e-4;
    }
    double ops = 2.0 * N * K * T;
    std::printf("%-20s INT8 %7.3f ms %5.2f TOPS (bad %d, max rel %.1e) | INT4-3P %7.3f ms %5.2f TOPS-equiv "
                "(bad %d, max rel %.1e) | speed-up %.2fx\n",
                sh.name, best8 * 1e3, ops / best8 / 1e12, bad8, worst8, best4 * 1e3,
                ops / best4 / 1e12, bad4, worst4, best8 / best4);
    allOk &= bad4 == 0 && bad8 == 0;
  }
  std::printf("%s\n", allOk ? "ALL CORRECT" : "MISMATCHES");
  return allOk ? 0 : 1;
}
