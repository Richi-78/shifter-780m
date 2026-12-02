// Token sampling on host logits: temperature, top-k, top-p, min-p, presence
// penalty. temperature <= 0 is greedy (ties -> lowest id).
#pragma once
#include <cstdint>
#include <random>
#include <span>
#include <unordered_set>
#include <utility>
#include <vector>

namespace eng {

struct SampleParams {
  float temperature = 0.0f, topP = 1.0f, minP = 0.0f, presence = 0.0f;
  uint32_t topK = 0;
};

struct SparseDist {
  std::vector<std::pair<uint32_t, double>> items; // (token_id, prob), normalized
};

uint32_t sample(std::span<const float> logits, const SampleParams &p, std::mt19937_64 &rng,
                const std::unordered_set<uint32_t> &seen);

SparseDist sample_dist(std::span<const float> logits, std::span<const uint32_t> idMap,
                       const SampleParams &p, const std::unordered_set<uint32_t> &seen);
uint32_t draw_dist(const SparseDist &d, std::mt19937_64 &rng);
bool verify_sample(uint32_t tok, const SparseDist &q, const SparseDist &p,
                   std::mt19937_64 &rng, uint32_t &correction);

} // namespace eng
