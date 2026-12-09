// Comprehensive Vulkan RDNA3 (gfx1103) EXL3 Trellis Experiment & Benchmark Suite
// Compares EXL3 mul1 (FP16 vs INT8-dp4a vs INT8-residual, plain u32 mul vs u24 split mul)
// directly against shifter-780m's native SHI4 / SQ6 / INT8 Vulkan kernels on real Qwen4 shapes!
#include "../../src/vk.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static uint16_t f32_to_f16(float x) {
  uint32_t u;
  std::memcpy(&u, &x, 4);
  uint32_t sign = (u >> 16) & 0x8000u;
  int exp = int((u >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = u & 0x7FFFFFu;
  if (exp <= 0) return uint16_t(sign);
  if (exp >= 31) return uint16_t(sign | 0x7C00u);
  return uint16_t(sign | (uint32_t(exp) << 10) | ((mant + 0x1000u) >> 13));
}

static float f16_to_f32(uint16_t h) {
  uint32_t sign = (uint32_t(h) & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x3FFu;
  uint32_t u;
  if (exp == 0) {
    if (mant == 0) u = sign;
    else {
      float f = std::ldexp(float(mant), -24);
      if (sign) f = -f;
      return f;
    }
  } else if (exp == 31) {
    u = sign | 0x7F800000u | (mant << 13);
  } else {
    u = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

static float mul1_decode_cpu(uint32_t s) {
  uint32_t h = (s & 0xFFFFu) * 0x83DCD12Du;
  uint32_t bsum = (h & 0xFFu) + ((h >> 8) & 0xFFu) + ((h >> 16) & 0xFFu) + ((h >> 24) & 0xFFu);
  float fv = f16_to_f32(uint16_t(0x6400u + bsum));
  const float k_inv = f16_to_f32(0x1EEEu);
  const float k_bias = f16_to_f32(0xC931u);
  return f16_to_f32(f32_to_f16(fv * k_inv + k_bias));
}

static void fwht128_cpu(float *x, uint32_t len) {
  for (uint32_t base = 0; base < len; base += 128) {
    for (uint32_t h = 1; h < 128; h <<= 1) {
      for (uint32_t i = 0; i < 128; i += h * 2) {
        for (uint32_t j = 0; j < h; ++j) {
          float u = x[base + i + j], v = x[base + i + j + h];
          x[base + i + j] = u + v;
          x[base + i + j + h] = u - v;
        }
      }
    }
    const float sc = 1.0f / std::sqrt(128.0f);
    for (uint32_t i = 0; i < 128; ++i) x[base + i] *= sc;
  }
}

// Reference CPU decode of a single [K, N] EXL3 mul1 trellis tile tensor -> W[k*N + n]
static void decode_exl3_cpu(const uint32_t *trellis, uint32_t K, uint32_t N, uint32_t bits,
                            std::vector<float> &W) {
  uint32_t KT = K / 16, NT = N / 16, words = 8 * bits;
  W.assign(size_t(K) * N, 0.0f);
  for (uint32_t kt = 0; kt < KT; ++kt) {
    for (uint32_t nt = 0; nt < NT; ++nt) {
      const uint32_t *ptr = trellis + (size_t(kt) * NT + nt) * words;
      for (uint32_t t = 0; t < 256; ++t) {
        uint32_t b0 = (t + 257u) * bits - 16u;
        uint32_t b1 = b0 + 16u;
        uint32_t i0 = (b0 >> 5) % words;
        uint32_t i1 = ((b1 - 1u) >> 5) % words;
        uint32_t s0 = (0u - b1) & 31u;
        uint64_t merged = (uint64_t(ptr[i0]) << 32) | uint64_t(ptr[i1]);
        uint32_t state = uint32_t((merged >> s0) & 0xFFFFu);
        uint32_t lane = t >> 3, j = t & 7;
        uint32_t m = lane & 3, col0 = lane >> 2;
        uint32_t nLoc = col0 + ((j >> 2) * 8u);
        uint32_t kLoc = (m * 2u) + (j & 1u) + (((j >> 1) & 1u) * 8u);
        W[size_t(kt * 16 + kLoc) * N + (nt * 16 + nLoc)] = mul1_decode_cpu(state);
      }
    }
  }
}

// Push constant structs matching our shaders
struct GemvFp16Push {
  uint64_t trellis, x_had, svh, out_, sel;
  uint32_t K, N, expertStrideBytes, xStrideH, outStrideF;
};
struct GemvI8Push {
  uint64_t trellis, a_rec, svh, out_, sel;
  uint32_t K, N, expertStrideBytes, aStrideB, outStrideF;
};
struct GemmF16Push {
  uint64_t trellis, x_had, svh, y, cnt, off;
  uint32_t K, N, T, expertStrideBytes, xStrideH, yStrideF;
};
struct GemmI8Push {
  uint64_t trellis, x_i8, x_scale, svh, y, cnt, off;
  uint32_t K, N, T, expertStrideBytes, xStrideB, yStrideF;
};
// Baseline shifter-780m push structs for direct head-to-head comparison
struct ShifterGemvI8Push {
  uint64_t w, a8, scaleOut, out_, sel;
  uint32_t K, rowsPerExpert, a8Stride, outStride;
};
struct ShifterGemvShi4Push {
  uint64_t w, corr, a8, scaleOut, out_, sel;
  uint32_t K, rowsPerExpert, a8Stride, outStride;
};
struct ShifterGemmPush {
  uint64_t w, a8, scaleOut, y, cnt, off, corr, tiles;
  uint32_t K, rows, rowsPerExpert, rowBase, T, ldy, yCol, wuStride, wuRow0;
};

static void quantize_act_i8_residual(const std::vector<float> &x, uint32_t K,
                                     std::vector<uint8_t> &rec) {
  rec.assign(16 + 2 * K, 0);
  float amax = 1e-12f;
  for (uint32_t k = 0; k < K; ++k) amax = std::max(amax, std::fabs(x[k]));
  float q1 = amax / 127.0f;
  float q2 = q1 / 254.0f;
  int64_t s1 = 0, s2 = 0;
  for (uint32_t k = 0; k < K; ++k) {
    int i1 = std::clamp(int(std::lrint(x[k] / q1)), -127, 127);
    float r = x[k] - q1 * float(i1);
    int i2 = std::clamp(int(std::lrint(r / q2)), -127, 127);
    rec[16 + k] = uint8_t(int8_t(i1));
    rec[16 + K + k] = uint8_t(int8_t(i2));
    s1 += i1;
    s2 += i2;
  }
  float sumTot = q1 * float(s1) + q2 * float(s2);
  std::memcpy(&rec[0], &q1, 4);
  std::memcpy(&rec[4], &q2, 4);
  std::memcpy(&rec[8], &sumTot, 4);
}

static void quantize_act_i8_single(const std::vector<float> &x, uint32_t K,
                                   std::vector<uint8_t> &rec) {
  rec.assign(16 + 2 * K, 0);
  float amax = 1e-12f;
  for (uint32_t k = 0; k < K; ++k) amax = std::max(amax, std::fabs(x[k]));
  float q1 = amax / 127.0f;
  float q2 = 0.0f;
  int64_t s1 = 0;
  for (uint32_t k = 0; k < K; ++k) {
    int i1 = std::clamp(int(std::lrint(x[k] / q1)), -127, 127);
    rec[16 + k] = uint8_t(int8_t(i1));
    s1 += i1;
  }
  float sumTot = q1 * float(s1);
  std::memcpy(&rec[0], &q1, 4);
  std::memcpy(&rec[4], &q2, 4);
  std::memcpy(&rec[8], &sumTot, 4);
}

static double cosine_sim(const std::vector<float> &a, const std::vector<float> &b, double *relL2 = nullptr) {
  double dot = 0, na = 0, nb = 0, diff = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    dot += double(a[i]) * double(b[i]);
    na += double(a[i]) * double(a[i]);
    nb += double(b[i]) * double(b[i]);
    double d = double(a[i]) - double(b[i]);
    diff += d * d;
  }
  if (relL2) *relL2 = std::sqrt(diff / std::max(nb, 1e-30));
  return dot / std::sqrt(std::max(na * nb, 1e-30));
}

int main() {
  vk::Gpu gpu(true);
  std::mt19937 rng(42);
  std::uniform_int_distribution<uint32_t> u32d(0, 0xFFFFFFFFu);
  std::normal_distribution<float> nd(0.0f, 1.0f);

  // =========================================================================
  // 1. CORRECTNESS VERIFICATION (K = 3, 4, 7) against CPU exact reference
  // =========================================================================
  std::printf("\n=== 1. Correctness Verification (CPU exact EXL3 mul1 + H128*svh vs Vulkan) ===\n");
  for (uint32_t bits : {3u, 4u, 7u}) {
    const uint32_t K = 512, N = 256, T = 128;
    const uint32_t tileWords = 8 * bits;
    std::vector<uint32_t> tr(size_t(K / 16) * (N / 16) * tileWords);
    for (auto &v : tr) v = u32d(rng);
    std::vector<uint16_t> svh_h(N);
    std::vector<float> svh_f(N);
    for (uint32_t n = 0; n < N; ++n) {
      float v = (rng() & 1) ? 1.0f : -1.0f;
      v *= (0.5f + 0.5f * float(n % 7) / 6.0f);
      svh_h[n] = f32_to_f16(v);
      svh_f[n] = f16_to_f32(svh_h[n]);
    }
    std::vector<float> W;
    decode_exl3_cpu(tr.data(), K, N, bits, W);

    // Prepare T=128 activations (FP16 + INT8)
    std::vector<uint16_t> xh(size_t(T) * K);
    std::vector<float> xf(size_t(T) * K);
    std::vector<int8_t> xi8(size_t(T) * K);
    std::vector<float> xsc(T);
    for (uint32_t t = 0; t < T; ++t) {
      float amax = 1e-12f;
      for (uint32_t k = 0; k < K; ++k) {
        uint16_t h = f32_to_f16(nd(rng) * 0.5f);
        xh[size_t(t) * K + k] = h;
        xf[size_t(t) * K + k] = f16_to_f32(h);
        amax = std::max(amax, std::fabs(xf[size_t(t) * K + k]));
      }
      xsc[t] = amax / 127.0f;
      for (uint32_t k = 0; k < K; ++k)
        xi8[size_t(t) * K + k] = int8_t(std::clamp(int(std::lrint(xf[size_t(t) * K + k] / xsc[t])), -127, 127));
    }

    // Reference y[t] = (x[t] @ W) -> H128 * svh
    std::vector<float> yref(size_t(T) * N, 0.0f);
    for (uint32_t t = 0; t < T; ++t) {
      for (uint32_t k = 0; k < K; ++k) {
        float xtk = xf[size_t(t) * K + k];
        for (uint32_t n = 0; n < N; ++n) yref[size_t(t) * N + n] += xtk * W[size_t(k) * N + n];
      }
      fwht128_cpu(&yref[size_t(t) * N], N);
      for (uint32_t n = 0; n < N; ++n) yref[size_t(t) * N + n] *= svh_f[n];
    }
    std::vector<float> yref0(yref.begin(), yref.begin() + N);

    // Upload buffers
    auto bTr = gpu.alloc(tr.size() * 4, "tr");
    auto bXh = gpu.alloc(xh.size() * 2, "xh");
    auto bSv = gpu.alloc(svh_h.size() * 2, "sv");
    auto bY  = gpu.alloc(yref.size() * 4, "y");
    auto bXi8 = gpu.alloc(xi8.size(), "xi8");
    auto bXsc = gpu.alloc(xsc.size() * 4, "xsc");
    gpu.upload(bTr, 0, tr.data(), tr.size() * 4);
    gpu.upload(bXh, 0, xh.data(), xh.size() * 2);
    gpu.upload(bSv, 0, svh_h.data(), svh_h.size() * 2);
    gpu.upload(bXi8, 0, xi8.data(), xi8.size());
    gpu.upload(bXsc, 0, xsc.data(), xsc.size() * 4);

    // Test GEMV FP16 (4 waves and 8 waves)
    for (uint32_t wg : {128u, 256u}) {
      auto p = gpu.pipeline("experiments/exl3/spv/exl3_gemv_fp16.spv", sizeof(GemvFp16Push), {bits, 0u, 1u, wg});
      GemvFp16Push pc{bTr.address, bXh.address, bSv.address, bY.address, 0, K, N, uint32_t(tr.size() * 4), K, N};
      gpu.begin(); gpu.dispatch(p, pc, N / 128, 1, 1); gpu.submit_wait();
      std::vector<float> got(N);
      gpu.download(bY, 0, got.data(), N * 4);
      double rel = 0, cos = cosine_sim(got, yref0, &rel);
      std::printf("  K=%u gemv_fp16 (wg=%u): cos=%.7f relL2=%.2e\n", bits, wg, cos, rel);
    }

    // Test GEMV INT8 (single & residual)
    for (uint32_t res : {0u, 1u}) {
      std::vector<uint8_t> rec;
      std::vector<float> x0(xf.begin(), xf.begin() + K);
      if (res) quantize_act_i8_residual(x0, K, rec);
      else quantize_act_i8_single(x0, K, rec);
      auto bRec = gpu.alloc(rec.size(), "rec");
      gpu.upload(bRec, 0, rec.data(), rec.size());
      auto p = gpu.pipeline("experiments/exl3/spv/exl3_gemv_i8.spv", sizeof(GemvI8Push), {bits, 0u, res, 1u, 256u});
      GemvI8Push pc{bTr.address, bRec.address, bSv.address, bY.address, 0, K, N, uint32_t(tr.size() * 4), uint32_t(rec.size()), N};
      gpu.begin(); gpu.dispatch(p, pc, N / 128, 1, 1); gpu.submit_wait();
      std::vector<float> got(N);
      gpu.download(bY, 0, got.data(), N * 4);
      double rel = 0, cos = cosine_sim(got, yref0, &rel);
      std::printf("  K=%u gemv_i8   (res=%u): cos=%.7f relL2=%.2e\n", bits, res, cos, rel);
      gpu.free(bRec);
    }

    // Test GEMM FP16 WMMA
    {
      auto p = gpu.pipeline("experiments/exl3/spv/exl3_gemm_f16.spv", sizeof(GemmF16Push), {bits, 0u, 1u, 1u});
      GemmF16Push pc{bTr.address, bXh.address, bSv.address, bY.address, 0, 0, K, N, T, uint32_t(tr.size() * 4), K, N};
      gpu.begin(); gpu.dispatch(p, pc, N / 128, T / 128, 1); gpu.submit_wait();
      std::vector<float> got(yref.size());
      gpu.download(bY, 0, got.data(), got.size() * 4);
      double rel = 0, cos = cosine_sim(got, yref, &rel);
      std::printf("  K=%u gemm_f16  (WMMA) : cos=%.7f relL2=%.2e\n", bits, cos, rel);
    }

    // Test GEMM INT8 WMMA (both TM=128 and TM=64!)
    for (uint32_t tm : {128u, 64u}) {
      auto p = gpu.pipeline("experiments/exl3/spv/exl3_gemm_i8.spv", sizeof(GemmI8Push), {bits, 0u, 1u, 1u, tm});
      GemmI8Push pc{bTr.address, bXi8.address, bXsc.address, bSv.address, bY.address, 0, 0, K, N, T, uint32_t(tr.size() * 4), K, N};
      gpu.begin(); gpu.dispatch(p, pc, N / 128, T / tm, 1); gpu.submit_wait();
      std::vector<float> got(yref.size());
      gpu.download(bY, 0, got.data(), got.size() * 4);
      double rel = 0, cos = cosine_sim(got, yref, &rel);
      std::printf("  K=%u gemm_i8  (TM=%3u): cos=%.7f relL2=%.2e\n", bits, tm, cos, rel);
    }

    gpu.free(bTr); gpu.free(bXh); gpu.free(bSv); gpu.free(bY); gpu.free(bXi8); gpu.free(bXsc);
  }

  // =========================================================================
  // 2. DECODE GEMV BENCHMARKS (Real Qwen4 shapes: Dense, MoE top-8, lm_head)
  // =========================================================================
  std::printf("\n=== 2. Decode GEMV Benchmarks (T=1, fused H128*svh, vs shifter-780m baseline) ===\n");
  struct DecShape { const char *name; uint32_t batch, N, K, exlBits; const char *baseMode; };
  std::vector<DecShape> decShapes = {
    {"gdn.in (7b vs I8)",     1, 12288, 2048, 7, "i8"},
    {"gdn.in (4b vs I8)",     1, 12288, 2048, 4, "i8"},
    {"gdn.out (7b vs I8)",    1,  2048, 4096, 7, "i8"},
    {"gdn.out (4b vs I8)",    1,  2048, 4096, 4, "i8"},
    {"moe.gu x8 (3b vs SHI4)",8,  1024, 2048, 3, "shi4"},
    {"moe.gu x8 (4b vs SHI4)",8,  1024, 2048, 4, "shi4"},
    {"moe.dn x8 (3b vs SHI4)",8,  2048,  512, 3, "shi4"},
    {"moe.dn x8 (4b vs SHI4)",8,  2048,  512, 4, "shi4"},
    {"lm_head 65K (4b)",      1, 65536, 2048, 4, "sq6"},
  };

  for (const auto &s : decShapes) {
    size_t oneBytes = size_t(s.batch) * s.K * s.N * s.exlBits / 8;
    uint32_t copies = std::max(1u, uint32_t((128ull << 20) / std::max<size_t>(oneBytes, 1)));
    copies = std::min(copies, 32u);
    size_t trBytes = oneBytes * copies;
    auto bTr = gpu.alloc(trBytes, "tr_dec");
    auto bXh = gpu.alloc(size_t(s.batch) * s.K * 2, "xh_dec");
    auto bAr = gpu.alloc(size_t(s.batch) * (16 + 2 * s.K), "ar_dec");
    auto bSv = gpu.alloc(size_t(s.batch) * s.N * 2, "sv_dec");
    auto bY  = gpu.alloc(size_t(s.batch) * s.N * 4, "y_dec");
    gpu.fill_zero(bTr); gpu.fill_zero(bXh); gpu.fill_zero(bAr); gpu.fill_zero(bSv);

    auto run_gemv_fp16 = [&](uint32_t wg) -> double {
      auto pipe = gpu.pipeline("experiments/exl3/spv/exl3_gemv_fp16.spv", sizeof(GemvFp16Push), {s.exlBits, 0u, 1u, wg});
      uint32_t expStride = uint32_t(size_t(s.K) * s.N * s.exlBits / 8);
      int reps = std::max(8, int(copies));
      gpu.begin();
      for (int r = 0; r < 3; ++r) {
        GemvFp16Push pc{bTr.address + (r % copies) * oneBytes, bXh.address, bSv.address, bY.address, 0, s.K, s.N, expStride, s.K, s.N};
        gpu.dispatch(pipe, pc, s.N / 128, s.batch, 1); gpu.barrier();
      }
      gpu.write_ts(0);
      for (int r = 0; r < reps; ++r) {
        GemvFp16Push pc{bTr.address + (r % copies) * oneBytes, bXh.address, bSv.address, bY.address, 0, s.K, s.N, expStride, s.K, s.N};
        gpu.dispatch(pipe, pc, s.N / 128, s.batch, 1); gpu.barrier();
      }
      gpu.write_ts(1);
      gpu.submit_wait();
      return gpu.read_ts(2)[1] / 1e6 / reps;
    };

    auto run_gemv_i8 = [&](uint32_t wg, uint32_t res) -> double {
      auto pipe = gpu.pipeline("experiments/exl3/spv/exl3_gemv_i8.spv", sizeof(GemvI8Push), {s.exlBits, 0u, res, 1u, wg});
      uint32_t expStride = uint32_t(size_t(s.K) * s.N * s.exlBits / 8);
      int reps = std::max(8, int(copies));
      gpu.begin();
      for (int r = 0; r < 3; ++r) {
        GemvI8Push pc{bTr.address + (r % copies) * oneBytes, bAr.address, bSv.address, bY.address, 0, s.K, s.N, expStride, 16u + 2u * s.K, s.N};
        gpu.dispatch(pipe, pc, s.N / 128, s.batch, 1); gpu.barrier();
      }
      gpu.write_ts(0);
      for (int r = 0; r < reps; ++r) {
        GemvI8Push pc{bTr.address + (r % copies) * oneBytes, bAr.address, bSv.address, bY.address, 0, s.K, s.N, expStride, 16u + 2u * s.K, s.N};
        gpu.dispatch(pipe, pc, s.N / 128, s.batch, 1); gpu.barrier();
      }
      gpu.write_ts(1);
      gpu.submit_wait();
      return gpu.read_ts(2)[1] / 1e6 / reps;
    };

    double t_f16_4 = run_gemv_fp16(128);
    double t_f16_8 = run_gemv_fp16(256);
    double t_i8_4  = run_gemv_i8(128, 0);
    double t_i8_8  = run_gemv_i8(256, 0);
    double t_i8_r  = run_gemv_i8(256, 1);

    // Baseline shifter-780m GEMV on same shape
    double t_base = 0.0;
    size_t baseBytes = 0;
    if (std::strcmp(s.baseMode, "i8") == 0) {
      baseBytes = size_t(s.batch) * s.N * s.K;
      uint32_t bc = std::min(32u, std::max(1u, uint32_t((128ull << 20) / std::max<size_t>(baseBytes, 1))));
      auto bw = gpu.alloc(baseBytes * bc, "bw"), ba = gpu.alloc(size_t(s.batch) * 4608, "ba"), bs = gpu.alloc(size_t(s.batch) * s.N * 2, "bs");
      gpu.fill_zero(bw); gpu.fill_zero(ba); gpu.fill_zero(bs);
      auto pipe = gpu.pipeline("build/spv/gemv_i8.spv", sizeof(ShifterGemvI8Push), {32u});
      int reps = std::max(8, int(bc));
      gpu.begin();
      for (int r = 0; r < 3; ++r) {
        ShifterGemvI8Push pc{bw.address + (r % bc) * baseBytes, ba.address, bs.address, bY.address, 0, s.K, s.N, 4608, s.N};
        gpu.dispatch(pipe, pc, s.N / 4, s.batch, 1); gpu.barrier();
      }
      gpu.write_ts(0);
      for (int r = 0; r < reps; ++r) {
        ShifterGemvI8Push pc{bw.address + (r % bc) * baseBytes, ba.address, bs.address, bY.address, 0, s.K, s.N, 4608, s.N};
        gpu.dispatch(pipe, pc, s.N / 4, s.batch, 1); gpu.barrier();
      }
      gpu.write_ts(1); gpu.submit_wait();
      t_base = gpu.read_ts(2)[1] / 1e6 / reps;
      gpu.free(bw); gpu.free(ba); gpu.free(bs);
    } else if (std::strcmp(s.baseMode, "shi4") == 0) {
      size_t wB = size_t(s.batch) * s.N * (s.K / 2);
      size_t cB = size_t(s.batch) * s.N * (s.K / 16);
      baseBytes = wB + cB;
      uint32_t bc = std::min(32u, std::max(1u, uint32_t((128ull << 20) / std::max<size_t>(baseBytes, 1))));
      auto bw = gpu.alloc(wB * bc, "bw"), bco = gpu.alloc(cB * bc, "bco"), ba = gpu.alloc(size_t(s.batch) * 4608, "ba"), bs = gpu.alloc(size_t(s.batch) * s.N * 2, "bs");
      gpu.fill_zero(bw); gpu.fill_zero(bco); gpu.fill_zero(ba); gpu.fill_zero(bs);
      uint32_t lanes = (s.K == 512) ? 16u : 32u;
      auto pipe = gpu.pipeline("build/spv/gemv_shi4.spv", sizeof(ShifterGemvShi4Push), {lanes});
      uint32_t rpw = 4u * (32u / lanes);
      int reps = std::max(8, int(bc));
      gpu.begin();
      for (int r = 0; r < 3; ++r) {
        ShifterGemvShi4Push pc{bw.address + (r % bc) * wB, bco.address + (r % bc) * cB, ba.address, bs.address, bY.address, 0, s.K, s.N, 4608, s.N};
        gpu.dispatch(pipe, pc, (s.N + rpw - 1) / rpw, s.batch, 1); gpu.barrier();
      }
      gpu.write_ts(0);
      for (int r = 0; r < reps; ++r) {
        ShifterGemvShi4Push pc{bw.address + (r % bc) * wB, bco.address + (r % bc) * cB, ba.address, bs.address, bY.address, 0, s.K, s.N, 4608, s.N};
        gpu.dispatch(pipe, pc, (s.N + rpw - 1) / rpw, s.batch, 1); gpu.barrier();
      }
      gpu.write_ts(1); gpu.submit_wait();
      t_base = gpu.read_ts(2)[1] / 1e6 / reps;
      gpu.free(bw); gpu.free(bco); gpu.free(ba); gpu.free(bs);
    } else if (std::strcmp(s.baseMode, "sq6") == 0) {
      baseBytes = size_t(s.batch) * s.N * (s.K / 32) * 25;
      auto bw = gpu.alloc(baseBytes, "bw"), ba = gpu.alloc(size_t(s.batch) * 4608, "ba"), bs = gpu.alloc(size_t(s.batch) * s.N * 2, "bs");
      gpu.fill_zero(bw); gpu.fill_zero(ba); gpu.fill_zero(bs);
      auto pipe = gpu.pipeline("build/spv/gemv_sq.spv", sizeof(ShifterGemvI8Push), {6u, 32u, 0u});
      gpu.begin();
      for (int r = 0; r < 3; ++r) {
        ShifterGemvI8Push pc{bw.address, ba.address, bs.address, bY.address, 0, s.K, s.N, 4608, s.N};
        gpu.dispatch(pipe, pc, s.N / 4, s.batch, 1); gpu.barrier();
      }
      gpu.write_ts(0);
      for (int r = 0; r < 8; ++r) {
        ShifterGemvI8Push pc{bw.address, ba.address, bs.address, bY.address, 0, s.K, s.N, 4608, s.N};
        gpu.dispatch(pipe, pc, s.N / 4, s.batch, 1); gpu.barrier();
      }
      gpu.write_ts(1); gpu.submit_wait();
      t_base = gpu.read_ts(2)[1] / 1e6 / 8.0;
      gpu.free(bw); gpu.free(ba); gpu.free(bs);
    }

    double exlGB = double(oneBytes) / 1e9;
    double bestF16 = std::min(t_f16_4, t_f16_8);
    double bestI8  = std::min(t_i8_4, t_i8_8);
    double best = std::min({bestF16, bestI8, t_i8_r});
    std::printf("%-23s | F16(4w)=%5.3f F16(8w)=%5.3f (%4.1fGB/s) | I8(4w)=%5.3f I8(8w)=%5.3f (%4.1fGB/s) I8res=%5.3f (%4.1f) | Base=%5.3fms (%4.1fGB/s) -> %.2fx\n",
                s.name,
                t_f16_4, t_f16_8, exlGB / (bestF16 / 1e3),
                t_i8_4, t_i8_8, exlGB / (bestI8 / 1e3),
                t_i8_r, exlGB / (t_i8_r / 1e3),
                t_base, (double(baseBytes) / 1e9) / (t_base / 1e3),
                t_base / best);

    gpu.free(bTr); gpu.free(bXh); gpu.free(bAr); gpu.free(bSv); gpu.free(bY);
  }

  // =========================================================================
  // 3. PREFILL DENSE GEMM BENCHMARK (T=1024, vs shifter-780m gemm_i8.spv)
  // =========================================================================
  std::printf("\n=== 3. Prefill Dense GEMM Benchmarks (T=1024, fused H128*svh, vs gemm_i8.spv) ===\n");
  struct DenseShape { const char *name; uint32_t N, K, bits; };
  std::vector<DenseShape> denseShapes = {
    {"gdn.in  (7b)", 12288, 2048, 7},
    {"gdn.in  (4b)", 12288, 2048, 4},
    {"attn.in (7b)",  9216, 2048, 7},
    {"gdn.out (7b)",  2048, 4096, 7},
    {"gdn.out (4b)",  2048, 4096, 4},
  };
  {
    const uint32_t T = 1024;
    auto bXh = gpu.alloc(size_t(T) * 4096 * 2, "xh_pf");
    auto bXi8 = gpu.alloc(size_t(T) * 4096, "xi8_pf");
    auto bXsc = gpu.alloc(size_t(T) * 4, "xsc_pf");
    auto bA8 = gpu.alloc(size_t(T) * 4608, "a8_pf");
    gpu.fill_zero(bXh); gpu.fill_zero(bXi8); gpu.fill_zero(bXsc); gpu.fill_zero(bA8);

    for (const auto &s : denseShapes) {
      size_t trB = size_t(s.K) * s.N * s.bits / 8;
      auto bTr = gpu.alloc(trB, "tr_pf");
      auto bSv = gpu.alloc(size_t(s.N) * 2, "sv_pf");
      auto bY  = gpu.alloc(size_t(T) * s.N * 4, "y_pf");
      gpu.fill_zero(bTr); gpu.fill_zero(bSv);

      auto bench_f16 = [&]() {
        auto p = gpu.pipeline("experiments/exl3/spv/exl3_gemm_f16.spv", sizeof(GemmF16Push), {s.bits, 0u, 1u, 4u});
        GemmF16Push pc{bTr.address, bXh.address, bSv.address, bY.address, 0, 0, s.K, s.N, T, uint32_t(trB), s.K, s.N};
        gpu.begin();
        for (int r = 0; r < 2; ++r) { gpu.dispatch(p, pc, s.N / 128, T / 128, 1); gpu.barrier(); }
        gpu.write_ts(0);
        for (int r = 0; r < 6; ++r) { gpu.dispatch(p, pc, s.N / 128, T / 128, 1); gpu.barrier(); }
        gpu.write_ts(1); gpu.submit_wait();
        return gpu.read_ts(2)[1] / 1e6 / 6.0;
      };
      auto bench_i8 = [&](uint32_t tm) {
        auto p = gpu.pipeline("experiments/exl3/spv/exl3_gemm_i8.spv", sizeof(GemmI8Push), {s.bits, 0u, 1u, 4u, tm});
        GemmI8Push pc{bTr.address, bXi8.address, bXsc.address, bSv.address, bY.address, 0, 0, s.K, s.N, T, uint32_t(trB), s.K, s.N};
        gpu.begin();
        for (int r = 0; r < 2; ++r) { gpu.dispatch(p, pc, s.N / 128, T / tm, 1); gpu.barrier(); }
        gpu.write_ts(0);
        for (int r = 0; r < 6; ++r) { gpu.dispatch(p, pc, s.N / 128, T / tm, 1); gpu.barrier(); }
        gpu.write_ts(1); gpu.submit_wait();
        return gpu.read_ts(2)[1] / 1e6 / 6.0;
      };
      double t_f16 = bench_f16();
      double t_i8_128 = bench_i8(128);
      double t_i8_64  = bench_i8(64);

      // Baseline gemm_i8.spv (128x128 INT8)
      auto bW = gpu.alloc(size_t(s.K) * s.N, "wi8_pf");
      gpu.fill_zero(bW);
      auto pBase = gpu.pipeline("build/spv/gemm_i8.spv", sizeof(ShifterGemmPush), {2u, 0u, 4608u});
      ShifterGemmPush gpc{bW.address, bA8.address, bSv.address, bY.address, 0, 0, 0, 0, s.K, s.N, 0, 0, T, s.N, 0, 0, 0};
      gpu.begin();
      for (int r = 0; r < 2; ++r) { gpu.dispatch(pBase, gpc, s.N / 128, T / 128, 1); gpu.barrier(); }
      gpu.write_ts(0);
      for (int r = 0; r < 6; ++r) { gpu.dispatch(pBase, gpc, s.N / 128, T / 128, 1); gpu.barrier(); }
      gpu.write_ts(1); gpu.submit_wait();
      double t_base = gpu.read_ts(2)[1] / 1e6 / 6.0;
      gpu.free(bW);

      double ops = 2.0 * T * s.N * s.K;
      std::printf("%-13s | F16(128)=%5.2fms (%4.2fT) | I8(128)=%5.2fms (%4.2fT) I8(64)=%5.2fms (%4.2fT) | BaseI8=%5.2fms (%4.2fT)\n",
                  s.name,
                  t_f16, ops / (t_f16 * 1e9),
                  t_i8_128, ops / (t_i8_128 * 1e9),
                  t_i8_64,  ops / (t_i8_64  * 1e9),
                  t_base,   ops / (t_base   * 1e9));
      gpu.free(bTr); gpu.free(bSv); gpu.free(bY);
    }
    gpu.free(bXh); gpu.free(bXi8); gpu.free(bXsc); gpu.free(bA8);
  }

  // =========================================================================
  // 4. PREFILL MoE ROUTED-EXPERT GEMM BENCHMARK (T=1024, top-8 of 256)
  // =========================================================================
  std::printf("\n=== 4. Prefill MoE Routed-Expert GEMM (T=1024, top-8 of 256, vs gemm.spv SHI4) ===\n");
  {
    const uint32_t T = 1024, E = 256, TOPK = 8;
    std::mt19937 mrng(5);
    std::vector<uint32_t> cnt(E, 0), off(E, 0);
    for (uint32_t t = 0; t < T; ++t) {
      std::vector<uint32_t> ex(E);
      for (uint32_t i = 0; i < E; ++i) ex[i] = i;
      std::shuffle(ex.begin(), ex.end(), mrng);
      for (uint32_t k = 0; k < TOPK; ++k) cnt[ex[k]]++;
    }
    uint32_t at = 0, mx = 0;
    for (uint32_t e = 0; e < E; ++e) { off[e] = at; at += cnt[e]; mx = std::max(mx, cnt[e]); }
    std::printf("  routed records=%u, avg=%.1f, max=%u tokens/expert\n", at, double(at) / E, mx);

    auto bCnt = gpu.alloc(E * 4, "cnt"), bOff = gpu.alloc(E * 4, "off");
    gpu.upload(bCnt, 0, cnt.data(), E * 4);
    gpu.upload(bOff, 0, off.data(), E * 4);

    struct MoeShape { const char *name; uint32_t N, K, bits; };
    for (MoeShape s : {MoeShape{"gate/up 3b", 1024, 2048, 3}, MoeShape{"gate/up 4b", 1024, 2048, 4},
                       MoeShape{"down    3b", 2048,  512, 3}, MoeShape{"down    4b", 2048,  512, 4}}) {
      size_t expBytes = size_t(s.K) * s.N * s.bits / 8;
      auto bTr = gpu.alloc(expBytes * E, "tr_moe");
      auto bXh = gpu.alloc(size_t(at) * s.K * 2, "xh_moe");
      auto bXi8 = gpu.alloc(size_t(at) * s.K, "xi8_moe");
      auto bXsc = gpu.alloc(size_t(at) * 4, "xsc_moe");
      auto bSv = gpu.alloc(size_t(E) * s.N * 2, "sv_moe");
      auto bY  = gpu.alloc(size_t(at) * s.N * 4, "y_moe");
      gpu.fill_zero(bTr); gpu.fill_zero(bXh); gpu.fill_zero(bXi8); gpu.fill_zero(bXsc); gpu.fill_zero(bSv);

      auto bench_f16 = [&]() {
        uint32_t gy = (mx + 127) / 128;
        auto p = gpu.pipeline("experiments/exl3/spv/exl3_gemm_f16.spv", sizeof(GemmF16Push), {s.bits, 0u, 1u, 1u});
        GemmF16Push pc{bTr.address, bXh.address, bSv.address, bY.address, bCnt.address, bOff.address,
                       s.K, s.N, T, uint32_t(expBytes), s.K, s.N};
        gpu.begin();
        for (int r = 0; r < 2; ++r) { gpu.dispatch(p, pc, s.N / 128, gy, E); gpu.barrier(); }
        gpu.write_ts(0);
        for (int r = 0; r < 6; ++r) { gpu.dispatch(p, pc, s.N / 128, gy, E); gpu.barrier(); }
        gpu.write_ts(1); gpu.submit_wait();
        return gpu.read_ts(2)[1] / 1e6 / 6.0;
      };
      auto bench_i8 = [&](uint32_t tm) {
        uint32_t gy = (mx + tm - 1) / tm;
        auto p = gpu.pipeline("experiments/exl3/spv/exl3_gemm_i8.spv", sizeof(GemmI8Push), {s.bits, 0u, 1u, 1u, tm});
        GemmI8Push pc{bTr.address, bXi8.address, bXsc.address, bSv.address, bY.address, bCnt.address, bOff.address,
                      s.K, s.N, T, uint32_t(expBytes), s.K, s.N};
        gpu.begin();
        for (int r = 0; r < 2; ++r) { gpu.dispatch(p, pc, s.N / 128, gy, E); gpu.barrier(); }
        gpu.write_ts(0);
        for (int r = 0; r < 6; ++r) { gpu.dispatch(p, pc, s.N / 128, gy, E); gpu.barrier(); }
        gpu.write_ts(1); gpu.submit_wait();
        return gpu.read_ts(2)[1] / 1e6 / 6.0;
      };
      double t_f16 = bench_f16();
      double t_i8_128 = bench_i8(128);
      double t_i8_64  = bench_i8(64);

      // Baseline shifter-780m gemm.spv (SHI4, CODEC=14, RPS=32 -> 128x64)
      auto bW = gpu.alloc(size_t(E) * s.N * (s.K / 2), "w_shi4");
      auto bC = gpu.alloc(size_t(E) * s.N * (s.K / 16), "c_shi4");
      auto bA8 = gpu.alloc(size_t(at) * 4608, "a8_moe");
      gpu.fill_zero(bW); gpu.fill_zero(bC); gpu.fill_zero(bA8);
      auto pBase = gpu.pipeline("build/spv/gemm.spv", sizeof(ShifterGemmPush), {14u, 32u});
      ShifterGemmPush gpc{bW.address, bA8.address, bSv.address, bY.address, bCnt.address, bOff.address, bC.address, 0,
                          s.K, s.N, s.N, 0, T, s.N, 0, 0, 0};
      uint32_t gyBase = (mx + 63) / 64;
      gpu.begin();
      for (int r = 0; r < 2; ++r) { gpu.dispatch(pBase, gpc, s.N / 128, gyBase, E); gpu.barrier(); }
      gpu.write_ts(0);
      for (int r = 0; r < 6; ++r) { gpu.dispatch(pBase, gpc, s.N / 128, gyBase, E); gpu.barrier(); }
      gpu.write_ts(1); gpu.submit_wait();
      double t_base = gpu.read_ts(2)[1] / 1e6 / 6.0;
      gpu.free(bW); gpu.free(bC); gpu.free(bA8);

      double ops = 2.0 * at * s.N * s.K;
      std::printf("  %-10s | F16(128)=%5.2fms (%4.2fT) | I8(128)=%5.2fms (%4.2fT) I8(64)=%5.2fms (%4.2fT) | SHI4=%5.2fms (%4.2fT)\n",
                  s.name,
                  t_f16, ops / (t_f16 * 1e9),
                  t_i8_128, ops / (t_i8_128 * 1e9),
                  t_i8_64,  ops / (t_i8_64  * 1e9),
                  t_base,   ops / (t_base   * 1e9));

      gpu.free(bTr); gpu.free(bXh); gpu.free(bXi8); gpu.free(bXsc); gpu.free(bSv); gpu.free(bY);
    }
    gpu.free(bCnt); gpu.free(bOff);
  }
  return 0;
}
