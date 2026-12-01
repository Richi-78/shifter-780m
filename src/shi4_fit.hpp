// SHI4-G8 fitting on the GPU (hip/fit.hip): M matrices of N x K at once.
#pragma once

#include "hsa_rt.hpp"

#include <cstdint>
#include <vector>

namespace fit {

struct Result {
  std::vector<uint32_t> q;   // [M*N][K/8] packed codes, nibble e of group at bit 4e
  std::vector<int8_t> r;     // [M*N][K/8]
  std::vector<float> co;     // [M*N] BF16-valued output scales
  std::vector<float> ci;     // [M][K] BF16-valued input scales
  std::vector<double> loss;  // [M] squared error in the rotated basis
  std::vector<double> norm;  // [M] squared norm of the rotated weights
};

// Deterministic +-1 signs for the H512 rotation of a K-column input space.
std::vector<float> signs_for(uint32_t K, uint64_t seed);

class Fitter {
public:
  // Buffers live in host (GTT) memory and are reused across fits: repeated
  // multi-GB VRAM allocations led to KFD queue evictions that the gfx1103 MES
  // failed to service (GPU reset).
  explicit Fitter(hrt::Runtime &rt);
  ~Fitter();
  // `bf16` holds M*N rows of K BF16 values (or `f32` FP32 values).
  Result fit(const uint16_t *bf16, const float *f32, uint32_t M, uint32_t N, uint32_t K,
             const std::vector<float> &signs, int iterations = 4);

private:
  void *buffer(int slot, std::size_t bytes);
  hrt::Runtime &rt_;
  void *buf_[16] = {};
  std::size_t size_[16] = {};
};

} // namespace fit
