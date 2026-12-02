// Decode-attention microbenchmark: attn_dec over synthetic FP16 KV for a
// range of context lengths, KV in device-local or host (GTT) memory.
//   build/bench_attn [host]
#include "../src/vk.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

struct AttnPush {
  uint64_t q, kcache, vcache, part;
  uint32_t nh, nkv, n, capacity, chunks;
};

int main(int argc, char **argv) {
  bool host = argc > 1 && !std::strcmp(argv[1], "host");
  const char *spv = argc > 2 ? argv[2] : "build/spv/attn_dec.spv";
  const uint32_t CH = argc > 3 ? uint32_t(std::atoi(argv[3])) : 128;
  vk::Gpu gpu;
  const uint32_t cap = 16384, nkv = 2, nh = 16, reps = 50;
  const size_t kvBytes = size_t(nkv) * cap * 256 * 2;
  vk::Buffer kv = host ? gpu.alloc_host(2 * kvBytes, "kv") : gpu.alloc(2 * kvBytes, "kv");
  vk::Buffer q = gpu.alloc(nh * 256 * 4, "q");
  vk::Buffer part = gpu.alloc(size_t(nh) * (cap / 64) * 258 * 4, "part");
  std::mt19937 rng(1);
  std::uniform_int_distribution<int> d(-2048, 2047);
  std::vector<uint16_t> h(2 * kvBytes / 2);
  std::normal_distribution<float> nd(0.f, 1.f);
  for (auto &x : h) { _Float16 f = _Float16(nd(rng)); std::memcpy(&x, &f, 2); }
  gpu.upload(kv, 0, h.data(), 2 * kvBytes);
  std::vector<float> qf(nh * 256);
  for (auto &x : qf) x = nd(rng) * 2.0f; // peaked enough to make the softmax matter
  gpu.upload(q, 0, qf.data(), qf.size() * 4);
  auto pipe = gpu.pipeline(spv, sizeof(AttnPush));
  { // warm-up: bring the GPU clocks up before measuring
    uint32_t n = cap, chunks = (n + CH - 1) / CH;
    AttnPush p{q.address, kv.address, kv.address + kvBytes, part.address, nh, nkv, n, cap, chunks};
    gpu.begin();
    for (int r = 0; r < 400; ++r) { gpu.dispatch(pipe, p, nkv, chunks); gpu.barrier(); }
    gpu.submit_wait();
  }
  for (uint32_t n : {300u, 1024u, 2048u, 3072u, 4096u, 4352u, 4608u, 5120u, 6144u, 8192u, 12288u, 16384u}) {
    uint32_t chunks = (n + CH - 1) / CH;
    AttnPush p{q.address, kv.address, kv.address + kvBytes, part.address, nh, nkv, n, cap, chunks};
    gpu.begin();
    gpu.write_ts(0);
    for (uint32_t r = 0; r < reps; ++r) {
      gpu.dispatch(pipe, p, nkv, chunks);
      gpu.barrier();
    }
    gpu.write_ts(1);
    gpu.submit_wait();
    auto ts = gpu.read_ts(2);
    double us = ts[1] / 1e3 / reps;
    double gbs = double(n) * nkv * 1024 / (us * 1e3);
    // Check: merge the partials on the CPU, compare with exact attention.
    std::vector<float> pv(size_t(nh) * chunks * 258);
    gpu.download(part, 0, pv.data(), pv.size() * 4);
    double worst = 0;
    auto half = [&](size_t i) { _Float16 f; std::memcpy(&f, &h[i], 2); return double(f); };
    for (uint32_t hd = 0; hd < nh; ++hd) {
      uint32_t kvh = hd / (nh / nkv);
      std::vector<double> sc(n), ref(256, 0.0), got(256, 0.0);
      double mx = -1e300, l = 0;
      for (uint32_t t = 0; t < n; ++t) {
        double s = 0;
        for (int e = 0; e < 256; ++e) s += double(qf[hd * 256 + e]) * half((size_t(kvh) * cap + t) * 256 + e);
        sc[t] = s / 16.0;
        mx = std::max(mx, sc[t]);
      }
      for (uint32_t t = 0; t < n; ++t) {
        double e = std::exp(sc[t] - mx);
        l += e;
        for (int k = 0; k < 256; ++k) ref[k] += e * half(kvBytes / 2 + (size_t(kvh) * cap + t) * 256 + k);
      }
      double gm = -1e300, gl = 0;
      for (uint32_t c = 0; c < chunks; ++c) gm = std::max(gm, double(pv[(size_t(hd) * chunks + c) * 258]));
      for (uint32_t c = 0; c < chunks; ++c) {
        const float *pc = &pv[(size_t(hd) * chunks + c) * 258];
        double f = std::exp(double(pc[0]) - gm);
        gl += pc[1] * f;
        for (int k = 0; k < 256; ++k) got[k] += pc[2 + k] * f;
      }
      double num = 0, den = 0;
      for (int k = 0; k < 256; ++k) {
        double a = ref[k] / l, b = got[k] / gl;
        num += (a - b) * (a - b);
        den += a * a;
      }
      { double e = std::sqrt(num / den); worst = std::isfinite(e) ? std::max(worst, e) : INFINITY; }
    }
    std::printf("n %5u  %8.1f us  %6.1f GB/s  rel err %.2e\n", n, us, gbs, worst);
  }
}
