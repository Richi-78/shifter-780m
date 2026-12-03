// SHI4-G8 fitting on Vulkan compute (src/shaders/fit_*.comp): the same
// algorithm and results as the HSA fitter (shi4_fit), on the queue that stays
// stable on this machine (long HSA jobs hit MES queue-eviction resets).
#pragma once

#include "shi4_fit.hpp"
#include "vk.hpp"

#include <filesystem>

namespace fit {

class VkFitter {
public:
  VkFitter(vk::Gpu &gpu, const std::filesystem::path &spvDir);
  ~VkFitter();
  Result fit(const uint16_t *bf16, uint32_t M, uint32_t N, uint32_t K, const std::vector<float> &signs,
             int iterations = 4, uint32_t hadamardBlock = 512);

private:
  vk::Buffer &buffer(int slot, std::size_t bytes);
  vk::Gpu &gpu_;
  vk::Pipeline rotate_, rows_, stats_;
  vk::Buffer buf_[10];
};

} // namespace fit
