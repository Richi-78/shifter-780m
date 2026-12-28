// Qwen4 verify: variable vs fixed K over 40 layers. Optional candidate SPV dir.
#include "../src/vk.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>
struct Bf16BatchedPush { uint64_t w, x, y, yBias; uint32_t K, wStride, xStride, rows, yStride; };
static bool check(vk::Gpu &gpu, const std::string &cand, uint32_t R, uint32_t BT) {
  constexpr uint32_t L = 40, K = 2048;
  if (BT * K * sizeof(float) > gpu.info().maxComputeSharedMemorySize) {
    std::printf("BT=%u: not enough shared memory, skipping fixed K\n", BT);
    return true;
  }
  std::mt19937 rng(5);
  std::normal_distribution<float> nd(0.f, 0.02f);
  std::vector<uint16_t> w(size_t(L) * R * K);
  for (auto &v : w) { float f = nd(rng); uint32_t u; std::memcpy(&u, &f, 4); v = uint16_t(u >> 16); }
  std::vector<float> x(BT * K);
  for (auto &v : x) v = nd(rng) * 50.f;
  vk::Buffer W = gpu.alloc(w.size() * 2, "w"), X = gpu.alloc(x.size() * 4, "x"), Y = gpu.alloc(size_t(L) * BT * R * 4, "y");
  gpu.upload(W, 0, w.data(), w.size() * 2);
  gpu.upload(X, 0, x.data(), x.size() * 4);
  auto pb = gpu.pipeline("build/spv/gemv_bf16_b.spv", sizeof(Bf16BatchedPush), {BT, 0u});
  auto pc = gpu.pipeline(cand + "/gemv_bf16_b.spv", sizeof(Bf16BatchedPush), {BT, 0u, K});
  auto run = [&](const vk::Pipeline &pp, int reps) {
    gpu.begin(); gpu.write_ts(0);
    for (int r = 0; r < reps; ++r)
      for (uint32_t l = 0; l < L; ++l) {
        Bf16BatchedPush q{W.address + uint64_t(l) * R * K * 2, X.address, Y.address + uint64_t(l) * BT * R * 4, 0, K, K, K, R, R};
        gpu.dispatch(pp, q, (R + 3) / 4); gpu.barrier();
      }
    gpu.write_ts(1); gpu.submit_wait();
    return gpu.read_ts(2)[1] / 1e3 / reps;
  };
  std::vector<float> yb(size_t(L) * BT * R), yc(yb.size());
  run(pb, 1); gpu.download(Y, 0, yb.data(), yb.size() * 4);
  gpu.fill_zero(Y);
  run(pc, 1); gpu.download(Y, 0, yc.data(), yc.size() * 4);
  double md = 0;
  for (size_t i = 0; i < yb.size(); ++i) md = std::max(md, double(std::fabs(yb[i] - yc[i])));
  std::array<double, 7> tb, tc;
  for (size_t i = 0; i < tb.size(); ++i) {
    if (i % 2) tc[i] = run(pc, 20);
    tb[i] = run(pb, 20);
    if (!(i % 2)) tc[i] = run(pc, 20);
  }
  std::sort(tb.begin(), tb.end());
  std::sort(tc.begin(), tc.end());
  std::printf("verify R=%u BT=%u, 40 layers: median %.0f -> %.0f us, max |diff| %.2e\n", R, BT, tb[3], tc[3], md);
  gpu.free(W);
  gpu.free(X);
  gpu.free(Y);
  return std::memcmp(yb.data(), yc.data(), yb.size() * sizeof(float)) == 0;
}

int main(int argc, char **argv) {
  std::string cand = argc > 1 ? argv[1] : "build/spv";
  vk::Gpu gpu;
  for (uint32_t rows : {257u, 64u, 640u})
    for (uint32_t bt = 2; bt <= 5; ++bt)
      if (!check(gpu, cand, rows, bt)) return 1;
  return 0;
}
