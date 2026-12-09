#include "../../src/vk.hpp"
#include <cstdio>
#include <vector>
struct GemvI8Push { uint64_t trellis, a_rec, svh, out_, sel; uint32_t K, N, expertStrideBytes, aStrideB, outStrideF; };
struct ShifterGemvI8Push { uint64_t w, a8, scaleOut, out_, sel; uint32_t K, rowsPerExpert, a8Stride, outStride; };
struct ShifterGemvShi4Push { uint64_t w, corr, a8, scaleOut, out_, sel; uint32_t K, rowsPerExpert, a8Stride, outStride; };
int main() {
  vk::Gpu gpu(false);
  // Warm up GPU DPM clock to full boost before timing!
  {
    auto bTr = gpu.alloc(64ull << 20, "w"), bAr = gpu.alloc(8192, "a"), bSv = gpu.alloc(131072, "s"), bY = gpu.alloc(262144, "y");
    gpu.fill_zero(bTr);
    auto p = gpu.pipeline("experiments/exl3/spv/exl3_gemv_i8_nstrip.spv", sizeof(GemvI8Push), {4u, 0u, 0u, 1u, 128u});
    gpu.begin();
    for (int r = 0; r < 60; ++r) {
      GemvI8Push pc{bTr.address, bAr.address, bSv.address, bY.address, 0, 2048, 65536, 64u << 20, 4112, 65536};
      gpu.dispatch(p, pc, 65536 / 128, 1, 1); gpu.barrier();
    }
    gpu.submit_wait();
    gpu.free(bTr); gpu.free(bAr); gpu.free(bSv); gpu.free(bY);
  }
  struct S { const char *name; uint32_t batch, N, K, bits; const char *base; };
  for (S s : {S{"gdn.in 7b",1,12288,2048,7,"i8"}, S{"gdn.in 4b",1,12288,2048,4,"i8"},
              S{"gdn.out 7b",1,2048,4096,7,"i8"}, S{"gdn.out 4b",1,2048,4096,4,"i8"},
              S{"moe.gu 3b",8,1024,2048,3,"shi4"}, S{"moe.gu 4b",8,1024,2048,4,"shi4"},
              S{"moe.dn 3b",8,2048,512,3,"shi4"},  S{"moe.dn 4b",8,2048,512,4,"shi4"},
              S{"lm_head 4b",1,65536,2048,4,"sq6"}}) {
    size_t one = size_t(s.batch) * s.K * s.N * s.bits / 8;
    uint32_t copies = std::min(32u, std::max(1u, uint32_t((128ull << 20) / std::max<size_t>(one, 1))));
    auto bTr = gpu.alloc(one * copies, "tr"), bAr = gpu.alloc(size_t(s.batch)*(16+2*s.K), "ar"), bSv = gpu.alloc(size_t(s.batch)*s.N*2, "sv"), bY = gpu.alloc(size_t(s.batch)*s.N*4, "y");
    gpu.fill_zero(bTr); gpu.fill_zero(bAr); gpu.fill_zero(bSv);
    auto run = [&](const char *spv, uint32_t wg, uint32_t res) {
      auto p = gpu.pipeline(spv, sizeof(GemvI8Push), {s.bits, 0u, res, 1u, wg});
      int reps = std::max(12, int(copies));
      gpu.begin();
      for (int r=0; r<4; ++r) { GemvI8Push pc{bTr.address+(r%copies)*one, bAr.address, bSv.address, bY.address, 0, s.K, s.N, uint32_t(one/s.batch), 16+2*s.K, s.N}; gpu.dispatch(p, pc, s.N/128, s.batch, 1); gpu.barrier(); }
      gpu.write_ts(0);
      for (int r=0; r<reps; ++r) { GemvI8Push pc{bTr.address+(r%copies)*one, bAr.address, bSv.address, bY.address, 0, s.K, s.N, uint32_t(one/s.batch), 16+2*s.K, s.N}; gpu.dispatch(p, pc, s.N/128, s.batch, 1); gpu.barrier(); }
      gpu.write_ts(1); gpu.submit_wait();
      return gpu.read_ts(2)[1] / 1e6 / reps;
    };
    double t_orig = std::min(run("experiments/exl3/spv/exl3_gemv_i8.spv", 128, 0), run("experiments/exl3/spv/exl3_gemv_i8.spv", 256, 0));
    double t_nstr = std::min(run("experiments/exl3/spv/exl3_gemv_i8_nstrip.spv", 128, 0), run("experiments/exl3/spv/exl3_gemv_i8_nstrip.spv", 256, 0));
    double t_res  = std::min(run("experiments/exl3/spv/exl3_gemv_i8_nstrip.spv", 128, 1), run("experiments/exl3/spv/exl3_gemv_i8_nstrip.spv", 256, 1));
    // Baseline
    double t_base = 0; size_t baseB = 0;
    if (s.base[0] == 'i') {
      baseB = size_t(s.batch) * s.N * s.K;
      uint32_t bc = std::min(32u, std::max(1u, uint32_t((128ull << 20) / baseB)));
      auto bw = gpu.alloc(baseB * bc, "bw"), ba = gpu.alloc(size_t(s.batch)*4608, "ba");
      gpu.fill_zero(bw); gpu.fill_zero(ba);
      auto p = gpu.pipeline("build/spv/gemv_i8.spv", sizeof(ShifterGemvI8Push), {32u});
      int reps = std::max(12, int(bc));
      gpu.begin();
      for (int r=0; r<4; ++r) { ShifterGemvI8Push pc{bw.address+(r%bc)*baseB, ba.address, bSv.address, bY.address, 0, s.K, s.N, 4608, s.N}; gpu.dispatch(p, pc, s.N/4, s.batch, 1); gpu.barrier(); }
      gpu.write_ts(0);
      for (int r=0; r<reps; ++r) { ShifterGemvI8Push pc{bw.address+(r%bc)*baseB, ba.address, bSv.address, bY.address, 0, s.K, s.N, 4608, s.N}; gpu.dispatch(p, pc, s.N/4, s.batch, 1); gpu.barrier(); }
      gpu.write_ts(1); gpu.submit_wait();
      t_base = gpu.read_ts(2)[1] / 1e6 / reps;
      gpu.free(bw); gpu.free(ba);
    } else if (s.base[1] == 'h') {
      size_t wB = size_t(s.batch)*s.N*(s.K/2), cB = size_t(s.batch)*s.N*(s.K/16);
      baseB = wB + cB;
      uint32_t bc = std::min(32u, std::max(1u, uint32_t((128ull << 20) / baseB)));
      auto bw = gpu.alloc(wB*bc, "bw"), bco = gpu.alloc(cB*bc, "bc"), ba = gpu.alloc(size_t(s.batch)*4608, "ba");
      gpu.fill_zero(bw); gpu.fill_zero(bco); gpu.fill_zero(ba);
      uint32_t lanes = (s.K == 512) ? 16u : 32u, rpw = 4u * (32u / lanes);
      auto p = gpu.pipeline("build/spv/gemv_shi4.spv", sizeof(ShifterGemvShi4Push), {lanes});
      int reps = std::max(12, int(bc));
      gpu.begin();
      for (int r=0; r<4; ++r) { ShifterGemvShi4Push pc{bw.address+(r%bc)*wB, bco.address+(r%bc)*cB, ba.address, bSv.address, bY.address, 0, s.K, s.N, 4608, s.N}; gpu.dispatch(p, pc, s.N/rpw, s.batch, 1); gpu.barrier(); }
      gpu.write_ts(0);
      for (int r=0; r<reps; ++r) { ShifterGemvShi4Push pc{bw.address+(r%bc)*wB, bco.address+(r%bc)*cB, ba.address, bSv.address, bY.address, 0, s.K, s.N, 4608, s.N}; gpu.dispatch(p, pc, s.N/rpw, s.batch, 1); gpu.barrier(); }
      gpu.write_ts(1); gpu.submit_wait();
      t_base = gpu.read_ts(2)[1] / 1e6 / reps;
      gpu.free(bw); gpu.free(bco); gpu.free(ba);
    } else {
      baseB = size_t(s.batch)*s.N*(s.K/32)*25;
      auto bw = gpu.alloc(baseB, "bw"), ba = gpu.alloc(size_t(s.batch)*4608, "ba");
      gpu.fill_zero(bw); gpu.fill_zero(ba);
      auto p = gpu.pipeline("build/spv/gemv_sq.spv", sizeof(ShifterGemvI8Push), {6u, 32u, 0u});
      gpu.begin();
      for (int r=0; r<4; ++r) { ShifterGemvI8Push pc{bw.address, ba.address, bSv.address, bY.address, 0, s.K, s.N, 4608, s.N}; gpu.dispatch(p, pc, s.N/4, s.batch, 1); gpu.barrier(); }
      gpu.write_ts(0);
      for (int r=0; r<10; ++r) { ShifterGemvI8Push pc{bw.address, ba.address, bSv.address, bY.address, 0, s.K, s.N, 4608, s.N}; gpu.dispatch(p, pc, s.N/4, s.batch, 1); gpu.barrier(); }
      gpu.write_ts(1); gpu.submit_wait();
      t_base = gpu.read_ts(2)[1] / 1e6 / 10.0;
      gpu.free(bw); gpu.free(ba);
    }
    double gb = double(one) / 1e9;
    double weightsB = double(size_t(s.batch) * s.K * s.N) / 1e9;
    std::printf("%-11s | K-maj=%5.3fms (%4.1fGB/s) | N-str=%5.3fms (%4.1fGB/s, %5.1fGw/s) | Res=%5.3fms (%4.1fGB/s) | Base=%5.3fms (%4.1fGB/s) -> %.2fx\n",
                s.name, t_orig, gb/(t_orig/1e3), t_nstr, gb/(t_nstr/1e3), weightsB/(t_nstr/1e3),
                t_res, gb/(t_res/1e3), t_base, (double(baseB)/1e9)/(t_base/1e3), t_base/t_nstr);
    gpu.free(bTr); gpu.free(bAr); gpu.free(bSv); gpu.free(bY);
  }
}
