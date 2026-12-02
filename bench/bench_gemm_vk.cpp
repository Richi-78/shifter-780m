// Prefill GEMM microbenchmark (Vulkan, gemm.comp): dense INT8 projections at
// engine shapes, 1024 tokens, A8 records without outliers; sampled outputs
// checked against exact integer dot products.
//   build/bench_gemm_vk [SPV]
#include "../src/vk.hpp"

#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

struct GemmPush {
  uint64_t w, a8, scaleOut, y, cnt, off, corr, tiles;
  uint32_t K, rows, rowsPerExpert, rowBase, T, ldy, yCol, wuStride, wuRow0;
};

int main(int argc, char **argv) {
  const char *spv = argc > 1 ? argv[1] : "build/spv/gemm.spv";
  vk::Gpu gpu;
  const uint32_t T = 1024, Rec = 4608;
  struct Shape { const char *name; uint32_t N, K; };
  const Shape shapes[] = {{"gdn.in", 12288, 2048}, {"attn.in", 9216, 2048}, {"gdn.out", 2048, 4096}, {"attn.out", 2048, 4096}};
  std::mt19937 rng(3);
  std::uniform_int_distribution<int> d(-127, 127);
  std::vector<uint8_t> recs(size_t(T) * Rec, 0);
  for (uint32_t t = 0; t < T; ++t) {
    float sc = 1.0f;
    std::memcpy(&recs[size_t(t) * Rec], &sc, 4);
    for (uint32_t k = 0; k < 4096; ++k) recs[size_t(t) * Rec + 512 + k] = uint8_t(int8_t(d(rng)));
  }
  vk::Buffer a8 = gpu.alloc(recs.size(), "a8");
  gpu.upload(a8, 0, recs.data(), recs.size());
  for (const Shape &s : shapes) {
    std::vector<int8_t> w(size_t(s.N) * s.K);
    for (auto &x : w) x = int8_t(d(rng));
    std::vector<uint16_t> so(s.N, 0x3F80);
    vk::Buffer wb = gpu.alloc(w.size(), "w"), sb = gpu.alloc(so.size() * 2, "so"), yb = gpu.alloc(size_t(T) * s.N * 4, "y");
    gpu.upload(wb, 0, w.data(), w.size());
    gpu.upload(sb, 0, so.data(), so.size() * 2);
    const uint32_t tm = std::getenv("TM") ? uint32_t(std::atoi(std::getenv("TM"))) : 64;
    const uint32_t sw = std::getenv("SW") ? uint32_t(std::atoi(std::getenv("SW"))) : 4;
    const uint32_t rps = std::getenv("RPS") ? uint32_t(std::atoi(std::getenv("RPS"))) : (s.N <= 4096 ? 16 : 32);
    auto pipe = tm == 128 ? gpu.pipeline(spv, sizeof(GemmPush), {sw})
                          : gpu.pipeline(spv, sizeof(GemmPush), {8u, rps});
    const uint32_t tn = tm == 128 ? 128 : 4 * rps;
    GemmPush g{wb.address, a8.address, sb.address, yb.address, 0, 0, 0, 0, s.K, s.N, 0, 0, T, s.N, 0};
    const int reps = 10;
    gpu.begin();
    for (int r = 0; r < 3; ++r) { gpu.dispatch(pipe, g, s.N / tn, T / tm, 1); gpu.barrier(); }
    gpu.write_ts(0);
    for (int r = 0; r < reps; ++r) { gpu.dispatch(pipe, g, s.N / tn, T / tm, 1); gpu.barrier(); }
    gpu.write_ts(1);
    gpu.submit_wait();
    double ms = gpu.read_ts(2)[1] / 1e6 / reps;
    std::vector<float> y(size_t(T) * s.N);
    gpu.download(yb, 0, y.data(), y.size() * 4);
    long bad = 0;
    for (uint32_t t = 0; t < T; t += 37)
      for (uint32_t n = 0; n < s.N; n += 53) {
        long ref = 0;
        for (uint32_t k = 0; k < s.K; ++k) ref += long(w[size_t(n) * s.K + k]) * int8_t(recs[size_t(t) * Rec + 512 + k]);
        if (std::fabs(double(y[size_t(t) * s.N + n]) - double(ref)) > 1e-3 * (1 + std::fabs(double(ref)))) ++bad;
      }
    std::printf("%-9s %5ux%-5u T=%u  %7.3f ms  %5.2f TOPS  %s\n", s.name, s.N, s.K, T, ms,
                2.0 * s.N * s.K * T / (ms * 1e9), bad ? "MISMATCH" : "exact");
    gpu.free(wb); gpu.free(sb); gpu.free(yb);
  }
}
