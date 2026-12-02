// Prefill flash-attention microbenchmark: attn_fa over an 8K prompt in
// 1024-token chunks (one attention layer of the engine's prefill), synthetic
// FP16 Q/K/V, sampled rows checked against exact attention.
//   build/bench_fa [SPV]
#include "../src/vk.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

struct FaPush {
  uint64_t qh, kcache, vcache, gate, out;
  uint32_t nh, nkv, pos0, capacity, T, gateStride;
};

static double h2d(uint16_t x) { _Float16 f; std::memcpy(&f, &x, 2); return double(f); }
static uint16_t d2h(float x) { _Float16 f = _Float16(x); uint16_t u; std::memcpy(&u, &f, 2); return u; }

int main(int argc, char **argv) {
  const char *spv = argc > 1 ? argv[1] : "build/spv/attn_fa.spv";
  vk::Gpu gpu;
  const uint32_t cap = 8192, nkv = 2, nh = 16, T = 1024, total = 8192, GS = nh * 256;
  const size_t kvElems = size_t(nkv) * cap * 256;
  std::mt19937 rng(7);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<uint16_t> kv(2 * kvElems), q(size_t(total) * nh * 256);
  for (auto &x : kv) x = d2h(nd(rng));
  for (auto &x : q) x = d2h(nd(rng) * 1.5f);
  std::vector<float> gate(size_t(T) * GS);
  for (auto &x : gate) x = nd(rng);
  vk::Buffer kvb = gpu.alloc(kv.size() * 2, "kv"), qb = gpu.alloc(q.size() * 2, "q");
  vk::Buffer gb = gpu.alloc(gate.size() * 4, "gate"), ob = gpu.alloc(size_t(total) * GS * 4, "out");
  gpu.upload(kvb, 0, kv.data(), kv.size() * 2);
  gpu.upload(qb, 0, q.data(), q.size() * 2);
  gpu.upload(gb, 0, gate.data(), gate.size() * 4);
  auto pipe = gpu.pipeline(spv, sizeof(FaPush));
  auto push = [&](uint32_t pos0) {
    return FaPush{qb.address + uint64_t(pos0) * nh * 256 * 2, kvb.address, kvb.address + kvElems * 2,
                  gb.address, ob.address + uint64_t(pos0) * GS * 4, nh, nkv, pos0, cap, T, GS};
  };
  for (int warm = 0; warm < 2; ++warm) {
    gpu.begin();
    for (uint32_t pos0 = 0; pos0 < total; pos0 += T) {
      gpu.write_ts(pos0 / T);
      gpu.dispatch(pipe, push(pos0), T / 16, nkv);
      gpu.barrier();
    }
    gpu.write_ts(total / T);
    gpu.submit_wait();
  }
  auto ts = gpu.read_ts(total / T + 1);
  for (uint32_t c = 0; c < total / T; ++c) std::printf("chunk %u: %.2f ms\n", c, (ts[c + 1] - ts[c]) / 1e6);
  double flop = 0;
  for (uint32_t t = 0; t < total; ++t) flop += 4.0 * nh * 256 * (t + 1);
  std::printf("8K prefill, one layer: %.1f ms (%.2f TFLOPS useful)\n", ts.back() / 1e6, flop / ts.back() / 1e3);

  std::vector<float> out(size_t(total) * GS);
  gpu.download(ob, 0, out.data(), out.size() * 4);
  double worst = 0;
  for (uint32_t t : {0u, 5u, 17u, 1023u, 1500u, 4100u, 8191u})
    for (uint32_t hd : {0u, 7u, 9u, 15u}) {
      uint32_t kvh = hd / (nh / nkv), n = t + 1;
      std::vector<double> sc(n), ref(256, 0.0);
      double mx = -1e300, l = 0;
      for (uint32_t k = 0; k < n; ++k) {
        double s = 0;
        for (int e = 0; e < 256; ++e)
          s += h2d(q[(size_t(t) * nh + hd) * 256 + e]) * h2d(kv[(size_t(kvh) * cap + k) * 256 + e]);
        sc[k] = s / 16.0;
        mx = std::max(mx, sc[k]);
      }
      for (uint32_t k = 0; k < n; ++k) {
        double e = std::exp(sc[k] - mx);
        l += e;
        for (int d = 0; d < 256; ++d) ref[d] += e * h2d(kv[kvElems + (size_t(kvh) * cap + k) * 256 + d]);
      }
      double num = 0, den = 0;
      for (int d = 0; d < 256; ++d) {
        double g = 1.0 / (1.0 + std::exp(-double(gate[size_t(t % T) * GS + hd * 256 + d])));
        double a = ref[d] / l * g, b = out[size_t(t) * GS + hd * 256 + d];
        num += (a - b) * (a - b);
        den += a * a;
      }
      { double e = std::sqrt(num / den); worst = std::isfinite(e) ? std::max(worst, e) : INFINITY; }
    }
  std::printf("worst sampled relative error %.2e\n", worst);
}
