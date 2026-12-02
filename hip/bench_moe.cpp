// Native INT4 (A4 three-product) MoE prefill kernels at the model's shapes:
// T tokens x 8 experts routed at random over 256 experts, gate/up (K 2048 ->
// 1024 rows per expert) and down (K 512 -> 2048 rows), including act_a4.
//   bench_moe build/hip/a4.hsaco build/hip/gemm.hsaco [T]
#include "../src/hsa_rt.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

struct QsArgs { const void *codes; void *qs; float *wsc; uint32_t N, K; };
struct ActArgs {
  const float *in; const uint32_t *tok, *sel, *map; const uint16_t *signs, *scaleIn;
  uint8_t *a, *u, *zs; float *s, *gs; uint32_t K, inStride, rowBase;
};
struct A4Args {
  const void *wq, *wr, *wqs; const float *wsc; const uint16_t *so; const void *aa, *au, *az;
  const float *s, *gs; float *y; uint32_t N, K, T, ldy; const uint32_t *cnt, *off; uint32_t rowBase, yCol;
};

int main(int argc, char **argv) {
  hrt::Runtime rt;
  rt.load(argv[1]);
  rt.load(argv[2]);
  const uint32_t T = argc > 3 ? uint32_t(std::stoul(argv[3])) : 1024, E = 256, TOP = 8, R = T * TOP;
  std::mt19937_64 rng(3);
  // Routing: each token picks 8 distinct experts; records grouped by expert.
  std::vector<std::vector<uint32_t>> byExpert(E);
  for (uint32_t t = 0; t < T; ++t) {
    std::vector<uint32_t> e(E);
    std::iota(e.begin(), e.end(), 0);
    std::shuffle(e.begin(), e.end(), rng);
    for (uint32_t j = 0; j < TOP; ++j) byExpert[e[j]].push_back(t);
  }
  std::vector<uint32_t> cnt(E), off(E), rtok, rexp, map(E);
  for (uint32_t e = 0, o = 0; e < E; ++e) {
    cnt[e] = uint32_t(byExpert[e].size()), off[e] = o, o += cnt[e], map[e] = e;
    for (auto t : byExpert[e]) rtok.push_back(t), rexp.push_back(e);
  }
  auto dev = [&](size_t n) { return rt.alloc_device(n + 256); };
  auto up = [&](const void *h, size_t n) { void *d = dev(n); rt.copy(d, h, n); return d; };
  auto rnd = [&](size_t n) { std::vector<uint8_t> v(n); for (auto &b : v) b = uint8_t(rng()); return v; };
  std::normal_distribution<float> nd(0, 1);
  struct Shape { const char *name; uint32_t K, N; };
  double total = 0;
  for (Shape sh : {Shape{"gate/up", 2048, 1024}, Shape{"down", 512, 2048}}) {
    const uint32_t K = sh.K, N = sh.N;
    auto codes = rnd(size_t(E) * N * K / 2), corr = rnd(size_t(E) * N * K / 16);
    void *dc = up(codes.data(), codes.size()), *dr = up(corr.data(), corr.size());
    void *dqs = dev(size_t(E) * N * K / 16);
    float *dwsc = static_cast<float *>(dev(size_t(E) * N * 4));
    for (uint64_t r0 = 0; r0 < uint64_t(E) * N; r0 += 16384) {
      QsArgs q{static_cast<uint8_t *>(dc) + r0 * K / 2, static_cast<uint8_t *>(dqs) + r0 * K / 16, dwsc + r0, 16384, K};
      rt.dispatch(rt.kernel("prep_qs"), &q, sizeof q, 16384, 1, 1, 256);
    }
    std::vector<uint16_t> so(size_t(E) * N, 0x3A80), sg(K), si(size_t(E) * K, 0x3F80);
    for (auto &s : sg) s = (rng() & 1) ? 0x3F80 : 0xBF80;
    std::vector<float> x(size_t(T) * K);
    for (auto &v : x) v = nd(rng);
    void *dso = up(so.data(), so.size() * 2), *dsg = up(sg.data(), sg.size() * 2), *dsi = up(si.data(), si.size() * 2);
    void *dx = up(x.data(), x.size() * 4), *dtok = up(rtok.data(), rtok.size() * 4), *dexp = up(rexp.data(), rexp.size() * 4);
    void *dmap = up(map.data(), map.size() * 4), *dcnt = up(cnt.data(), cnt.size() * 4), *doff = up(off.data(), off.size() * 4);
    uint8_t *da = static_cast<uint8_t *>(dev(size_t(R) * K / 2)), *du = static_cast<uint8_t *>(dev(size_t(R) * K / 16)),
            *dz = static_cast<uint8_t *>(dev(size_t(R) * K / 16));
    float *ds = static_cast<float *>(dev(R * 4)), *dg = static_cast<float *>(dev(R * 4)),
          *dy = static_cast<float *>(dev(size_t(R) * N * 4));
    ActArgs aa{static_cast<float *>(dx), static_cast<uint32_t *>(dtok), static_cast<uint32_t *>(dexp),
               static_cast<uint32_t *>(dmap), static_cast<uint16_t *>(dsg), static_cast<uint16_t *>(dsi),
               da, du, dz, ds, dg, K, K, 0};
    A4Args g{dc, dr, dqs, dwsc, static_cast<uint16_t *>(dso), da, du, dz, ds, dg, dy, N, K, T, N,
             static_cast<uint32_t *>(dcnt), static_cast<uint32_t *>(doff), 0, 0};
    double bestA = 1e9, bestG = 1e9;
    for (int r = 0; r < 4; ++r) {
      bestA = std::min(bestA, rt.dispatch(rt.kernel("act_a4"), &aa, sizeof aa, R, 1, 1, 256));
      bestG = std::min(bestG, rt.dispatch(rt.kernel("gemm_a4_3p"), &g, sizeof g, N / 128, (T + 63) / 64, E, 256));
    }
    double ops = 2.0 * R * N * K;
    std::printf("%-8s act_a4 %6.2f ms  gemm %6.2f ms (%5.2f TOPS-equiv)  per layer %6.2f ms\n", sh.name, bestA * 1e3,
                bestG * 1e3, ops / bestG / 1e12, (bestA + bestG) * 1e3);
    total += bestA + bestG;
  }
  std::printf("routed experts, %u tokens: %.2f ms per layer, %.0f ms for 40 layers\n", T, total * 1e3, 40 * total * 1e3);
  return 0;
}
