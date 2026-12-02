// Routed-expert GEMM microbenchmark (Vulkan, gemm.comp expert mode, SQ4
// codec): 1024 tokens x top-8 of 256 experts, gate/up (1024 x 2048) and down
// (2048 x 512) shapes; sampled outputs checked against a CPU decode.
//   build/bench_moe_vk [SPV]
#include "../src/vk.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

struct GemmPush {
  uint64_t w, a8, scaleOut, y, cnt, off, corr, tiles;
  uint32_t K, rows, rowsPerExpert, rowBase, T, ldy, yCol, wuStride, wuRow0;
};

static int sq4_weight(const uint8_t *blk, uint32_t e) {
  int code = (blk[e / 2] >> (4 * (e % 2))) & 15;
  if (code >= 8) code -= 16;
  uint32_t st = (blk[16] >> (2 * (e / 8))) & 3;
  return (2 * code + int(st & 1)) << (st >> 1);
}

int main(int argc, char **argv) {
  const char *spv = argc > 1 ? argv[1] : "build/spv/gemm.spv";
  vk::Gpu gpu;
  const uint32_t T = 1024, E = 256, TOPK = 8, Rec = 4608;
  std::mt19937 rng(5);
  // Routing: each token picks 8 distinct experts; records grouped by expert.
  std::vector<std::vector<uint32_t>> byExp(E);
  for (uint32_t t = 0; t < T; ++t) {
    std::vector<uint32_t> ex(E);
    for (uint32_t i = 0; i < E; ++i) ex[i] = i;
    std::shuffle(ex.begin(), ex.end(), rng);
    for (uint32_t k = 0; k < TOPK; ++k) byExp[ex[k]].push_back(t);
  }
  std::vector<uint32_t> cnt(E), off(E);
  uint32_t at = 0, mx = 0;
  for (uint32_t e = 0; e < E; ++e) { off[e] = at; cnt[e] = uint32_t(byExp[e].size()); at += cnt[e]; mx = std::max(mx, cnt[e]); }
  std::printf("records %u, max tokens per expert %u\n", at, mx);
  std::uniform_int_distribution<int> d(-127, 127), byte(0, 255);
  vk::Buffer cb = gpu.alloc(E * 4, "cnt"), ob = gpu.alloc(E * 4, "off");
  gpu.upload(cb, 0, cnt.data(), E * 4);
  gpu.upload(ob, 0, off.data(), E * 4);
  struct Shape { const char *name; uint32_t N, K; };
  for (Shape s : {Shape{"gate/up", 1024, 2048}, Shape{"down", 2048, 512}}) {
    std::vector<uint8_t> recs(size_t(at) * Rec, 0);
    for (uint32_t r = 0; r < at; ++r) {
      float sc = 1.0f;
      std::memcpy(&recs[size_t(r) * Rec], &sc, 4);
      for (uint32_t k = 0; k < s.K; ++k) recs[size_t(r) * Rec + 512 + k] = uint8_t(int8_t(d(rng)));
    }
    const size_t wBytes = size_t(E) * s.N * (s.K / 32) * 17;
    std::vector<uint8_t> w(wBytes);
    for (auto &x : w) x = uint8_t(byte(rng));
    std::vector<uint16_t> so(size_t(E) * s.N, 0x3F80);
    vk::Buffer rb = gpu.alloc(recs.size(), "recs"), wb = gpu.alloc(w.size(), "w"), sb = gpu.alloc(so.size() * 2, "so");
    vk::Buffer yb = gpu.alloc(size_t(at) * s.N * 4, "y");
    gpu.upload(rb, 0, recs.data(), recs.size());
    gpu.upload(wb, 0, w.data(), w.size());
    gpu.upload(sb, 0, so.data(), so.size() * 2);
    auto pipe = gpu.pipeline(spv, sizeof(GemmPush), {4u, 32u});
    GemmPush g{wb.address, rb.address, sb.address, yb.address, cb.address, ob.address, 0, 0,
               s.K, s.N, s.N, 0, T, s.N, 0, 0, 0};
    const uint32_t gy = std::getenv("GY") ? uint32_t(std::atoi(std::getenv("GY"))) : (T + 63) / 64;
    const int reps = 10;
    gpu.begin();
    for (int r = 0; r < 2; ++r) { gpu.dispatch(pipe, g, s.N / 128, gy, E); gpu.barrier(); }
    gpu.write_ts(0);
    for (int r = 0; r < reps; ++r) { gpu.dispatch(pipe, g, s.N / 128, gy, E); gpu.barrier(); }
    gpu.write_ts(1);
    gpu.submit_wait();
    double ms = gpu.read_ts(2)[1] / 1e6 / reps;
    std::vector<float> y(size_t(at) * s.N);
    gpu.download(yb, 0, y.data(), y.size() * 4);
    long bad = 0, checked = 0;
    for (uint32_t e = 0; e < E; e += 17)
      for (uint32_t j = 0; j < cnt[e]; j += 3)
        for (uint32_t n = 0; n < s.N; n += 101) {
          uint32_t rec = off[e] + j;
          long ref = 0;
          const uint8_t *row = &w[(size_t(e) * s.N + n) * (s.K / 32) * 17];
          for (uint32_t k = 0; k < s.K; ++k)
            ref += long(sq4_weight(row + (k / 32) * 17, k % 32)) * int8_t(recs[size_t(rec) * Rec + 512 + k]);
          ++checked;
          if (std::fabs(double(y[size_t(rec) * s.N + n]) - double(ref)) > 1e-3 * (1 + std::fabs(double(ref)))) ++bad;
        }
    double ops = 2.0 * at * s.N * s.K;
    std::printf("%-8s %4ux%-4u  %7.3f ms  %5.2f TOPS  %s (%ld checked)\n", s.name, s.N, s.K, ms, ops / (ms * 1e9),
                bad ? "MISMATCH" : "exact", checked);
    gpu.free(rb); gpu.free(wb); gpu.free(sb); gpu.free(yb);
  }
}
