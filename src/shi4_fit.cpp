#include "shi4_fit.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>

namespace fit {

namespace {
struct RotArgs { const void *src; const float *srcF; const float *signs; float *dst; uint32_t K, srcF32; };
struct FitArgs { const float *w, *ci; uint32_t *q; int8_t *r; float *co, *loss; uint32_t N, K; };
struct StatArgs { const float *w; const uint32_t *q; const int8_t *r; const float *co; double *num, *den; uint32_t N, K, M; };

float bf16_round(float x) {
  uint32_t u;
  std::memcpy(&u, &x, 4);
  u += 0x7FFFu + ((u >> 16) & 1u);
  u &= 0xFFFF0000u;
  std::memcpy(&x, &u, 4);
  return x;
}

struct Dev {
  hrt::Runtime &rt;
  void *p;
  Dev(hrt::Runtime &r, std::size_t n) : rt(r), p(r.alloc_device(n)) {}
  ~Dev() { rt.free(p); }
  template <class T> T *as() const { return static_cast<T *>(p); }
};
} // namespace

std::vector<float> signs_for(uint32_t K, uint64_t seed) {
  std::mt19937_64 rng(seed * 0x9E3779B97F4A7C15ull + K);
  std::vector<float> s(K);
  for (auto &v : s) v = (rng() & 1) ? 1.0f : -1.0f;
  return s;
}

Fitter::Fitter(hrt::Runtime &rt) : rt_(rt) {}

Result Fitter::fit(const uint16_t *bf16, const float *f32, uint32_t M, uint32_t N, uint32_t K,
                   const std::vector<float> &signs, int iterations) {
  if (K % 512 || K > 4096 || signs.size() != K)
    throw hrt::Error("fit: K must be a multiple of 512, at most 4096");
  const uint64_t rows = uint64_t(M) * N, G = K / 8;
  Dev src(rt_, rows * K * (f32 ? 4 : 2)), w(rt_, rows * K * 4), sg(rt_, K * 4);
  Dev ci(rt_, uint64_t(M) * K * 4), q(rt_, rows * G * 4), r(rt_, rows * G), co(rt_, rows * 4),
      loss(rt_, rows * 4), num(rt_, uint64_t(M) * K * 8), den(rt_, uint64_t(M) * K * 8);
  rt_.copy(src.p, f32 ? static_cast<const void *>(f32) : bf16, rows * K * (f32 ? 4 : 2));
  rt_.copy(sg.p, signs.data(), K * 4);
  RotArgs ra{f32 ? nullptr : src.p, f32 ? src.as<float>() : nullptr, sg.as<float>(), w.as<float>(), K,
             f32 ? 1u : 0u};
  rt_.dispatch(rt_.kernel("rotate_rows"), &ra, sizeof ra, uint32_t(rows), 1, 1, 256);

  Result best;
  best.q.resize(rows * G);
  best.r.resize(rows * G);
  best.co.resize(rows);
  best.ci.resize(uint64_t(M) * K);
  best.loss.assign(M, INFINITY);
  best.norm.assign(M, 0.0);
  {
    std::vector<float> wr(rows * K);
    rt_.copy(wr.data(), w.p, rows * K * 4);
    for (uint32_t m = 0; m < M; ++m)
      for (uint64_t i = uint64_t(m) * N * K; i < uint64_t(m + 1) * N * K; ++i)
        best.norm[m] += double(wr[i]) * wr[i];
  }

  std::vector<float> ciHost(uint64_t(M) * K, 1.0f);
  std::vector<uint32_t> qh(rows * G);
  std::vector<int8_t> rh(rows * G);
  std::vector<float> coh(rows), lossh(rows);
  std::vector<double> numh(uint64_t(M) * K), denh(uint64_t(M) * K);
  for (int it = 0; it <= iterations; ++it) {
    rt_.copy(ci.p, ciHost.data(), ciHost.size() * 4);
    FitArgs fa{w.as<float>(), ci.as<float>(), q.as<uint32_t>(), r.as<int8_t>(), co.as<float>(),
               loss.as<float>(), N, K};
    rt_.dispatch(rt_.kernel("fit_rows"), &fa, sizeof fa, uint32_t(rows), 1, 1, 256);
    rt_.copy(lossh.data(), loss.p, rows * 4);
    std::vector<char> take(M, 0);
    for (uint32_t m = 0; m < M; ++m) {
      double l = 0;
      for (uint32_t n = 0; n < N; ++n) l += lossh[uint64_t(m) * N + n];
      if (l < best.loss[m]) best.loss[m] = l, take[m] = 1;
    }
    bool any = std::any_of(take.begin(), take.end(), [](char c) { return c; });
    if (any) {
      rt_.copy(qh.data(), q.p, qh.size() * 4);
      rt_.copy(rh.data(), r.p, rh.size());
      rt_.copy(coh.data(), co.p, rows * 4);
      for (uint32_t m = 0; m < M; ++m) {
        if (!take[m]) continue;
        uint64_t r0 = uint64_t(m) * N;
        std::copy(qh.begin() + r0 * G, qh.begin() + (r0 + N) * G, best.q.begin() + r0 * G);
        std::copy(rh.begin() + r0 * G, rh.begin() + (r0 + N) * G, best.r.begin() + r0 * G);
        std::copy(coh.begin() + r0, coh.begin() + r0 + N, best.co.begin() + r0);
        std::copy(ciHost.begin() + uint64_t(m) * K, ciHost.begin() + uint64_t(m + 1) * K,
                  best.ci.begin() + uint64_t(m) * K);
      }
    }
    if (it == iterations)
      break;
    StatArgs sa{w.as<float>(), q.as<uint32_t>(), r.as<int8_t>(), co.as<float>(), num.as<double>(),
                den.as<double>(), N, K, M};
    rt_.dispatch(rt_.kernel("col_stats"), &sa, sizeof sa, uint32_t((uint64_t(M) * K + 255) / 256), 1,
                 1, 256);
    rt_.copy(numh.data(), num.p, numh.size() * 8);
    rt_.copy(denh.data(), den.p, denh.size() * 8);
    for (uint32_t m = 0; m < M; ++m) {
      std::vector<double> lg(K);
      for (uint32_t k = 0; k < K; ++k) {
        double u = std::max(numh[uint64_t(m) * K + k] / std::max(denh[uint64_t(m) * K + k], 1e-30), 1e-30);
        lg[k] = std::log2(u);
      }
      std::vector<double> sorted = lg;
      std::nth_element(sorted.begin(), sorted.begin() + K / 2, sorted.end());
      double med = sorted[K / 2];
      if (K % 2 == 0) {
        double lo = *std::max_element(sorted.begin(), sorted.begin() + K / 2);
        med = 0.5 * (med + lo);
      }
      for (uint32_t k = 0; k < K; ++k) {
        double u = std::clamp(std::exp2(lg[k] - med), 0.25, 4.0);
        ciHost[uint64_t(m) * K + k] = bf16_round(float(u));
      }
    }
  }
  return best;
}

} // namespace fit
