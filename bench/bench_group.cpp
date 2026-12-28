// Verify group/group_small against a CPU reference, then time 40 dispatches.
// Usage: build/bench_group [SPV_DIR]
#include "../src/vk.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

namespace {
struct GroupPush {
  uint64_t sel, cnt, off, tok, exp, pos, a, b;
  uint32_t T, K, E, gxGu, gxDn, tm;
};

void check(vk::Gpu &gpu, const vk::Pipeline &pipe, uint32_t T, uint32_t K, uint32_t E, uint32_t tm) {
  const bool small = tm == 0;
  const uint32_t n = T * K;
  std::mt19937 rng(780);
  std::vector<uint32_t> ids(n), cnt(E), off(E), list, experts(E);
  std::iota(experts.begin(), experts.end(), 0u);
  uint32_t live = 0;
  for (uint32_t t = 0; t < T; ++t) {
    // One hot expert at the very end, plus gaps in the active expert list.
    std::shuffle(experts.begin(), experts.end() - 1, rng);
    for (uint32_t j = 0; j < K; ++j) {
      uint32_t e = j == 0 ? E - 1 : experts[j - 1];
      ids[t * K + j] = e;
      ++cnt[e];
    }
  }
  for (uint32_t e = 0; e < E; ++e) {
    off[e] = live;
    live += cnt[e];
    if (small) {
      if (cnt[e]) list.push_back(e);
    } else {
      for (uint32_t i = 0; i * tm < cnt[e]; ++i) list.push_back((e << 16) | i);
    }
  }

  const uint32_t stride = std::max(n, 256u);
  std::vector<uint32_t> data(8 * stride, UINT32_MAX - 1);
  std::copy(ids.begin(), ids.end(), data.begin());
  auto buf = gpu.alloc(data.size() * 4, "group test");
  gpu.upload(buf, 0, data.data(), data.size() * 4);
  auto addr = [&](uint32_t i) { return buf.address + i * stride * 4; };
  GroupPush p{addr(0), addr(1), addr(2), addr(3), addr(4), addr(5),
              addr(small ? 6 : 7), addr(small ? 7 : 6), T, K, E, 4, 16, tm};
  auto run = [&](uint32_t reps) {
    gpu.begin();
    gpu.write_ts(0);
    for (uint32_t i = 0; i < reps; ++i) {
      gpu.dispatch(pipe, p, 1);
      gpu.barrier();
    }
    gpu.write_ts(1);
    gpu.submit_wait();
    return gpu.read_ts(2)[1] / 1e3 * 40 / reps;
  };
  run(1);
  gpu.download(buf, 0, data.data(), data.size() * 4);
  auto row = [&](uint32_t i) { return data.data() + i * stride; };
  uint32_t gy = uint32_t(list.size());
  std::array<uint32_t, 6> ind{4, gy, 1, 16, gy, 1};
  if (!std::equal(cnt.begin(), cnt.end(), row(1)) || !std::equal(off.begin(), off.end(), row(2)) ||
      !std::equal(list.begin(), list.end(), row(6)) || !std::equal(ind.begin(), ind.end(), row(7)))
    throw vk::Error("incorrect group counts, offsets, tile list or indirect dispatch");
  // Atomic scatter order within an expert may vary, but pos must invert it.
  std::vector<bool> seen(live);
  for (uint32_t i = 0; i < n; ++i) {
    uint32_t e = ids[i], r = row(5)[i];
    if (r < off[e] || r >= off[e] + cnt[e] || seen[r] || row(4)[r] != e || row(3)[r] != i / K)
      throw vk::Error("incorrect group scatter");
    seen[r] = true;
  }
  std::array<double, 7> times;
  for (auto &us : times) us = run(small ? 1000 : 40);
  std::sort(times.begin(), times.end());
  std::printf("%s T=%u K=%u E=%u tm=%u: OK, median %.1f us / 40 layers\n",
              small ? "verify" : "prefill", T, K, E, tm, times[times.size() / 2]);
  gpu.free(buf);
}
} // namespace

int main(int argc, char **argv) {
  std::filesystem::path dir = argc > 1 ? argv[1] : "build/spv";
  vk::Gpu gpu;
  auto small = gpu.pipeline(dir / "group_small.spv", sizeof(GroupPush));
  auto group = gpu.pipeline(dir / "group.spv", sizeof(GroupPush));
  check(gpu, small, 4, 8, 256, 0);
  check(gpu, small, 5, 16, 256, 0);
  check(gpu, small, 8, 8, 128, 0);
  check(gpu, group, 257, 8, 128, 64);
  check(gpu, group, 4096, 8, 256, 128);
  check(gpu, group, 4096, 16, 256, 128);
}
