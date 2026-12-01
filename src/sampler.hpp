// Token sampling on host logits: temperature, top-k, top-p, min-p, presence
// penalty. temperature <= 0 is greedy (ties -> lowest id).
#pragma once
#include <cstdint>
#include <random>
#include <span>
#include <unordered_set>
#include <vector>

namespace eng {

struct SampleParams {
  float temperature = 0.0f, topP = 1.0f, minP = 0.0f, presence = 0.0f;
  uint32_t topK = 0;
};

uint32_t sample(std::span<const float> logits, const SampleParams &p, std::mt19937_64 &rng,
                const std::unordered_set<uint32_t> &seen);

} // namespace eng
