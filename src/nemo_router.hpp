#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <span>

namespace eng::nemo {

constexpr unsigned experts = 512, topK = 10, maxBatch = 12;
using Selection = std::array<uint32_t, topK>;

// A tile contains 4, 2 or 1 token/rank slots for the same expert. Only
// dispatch order changes: the shader writes back to the original rank.
struct ExpertPlan {
  static constexpr std::array<unsigned, 3> widths{4, 2, 1};
  std::array<unsigned, 3> tiles{};
};

inline ExpertPlan group_experts(std::span<const uint32_t> ids, std::span<uint32_t> order) {
  if (order.size() != ids.size() || ids.size() > maxBatch * topK)
    throw std::invalid_argument("invalid expert permutation size");
  std::array<uint32_t, maxBatch * topK> next;
  std::array<uint32_t, experts> head{}, count{};
  for (size_t j = ids.size(); j-- > 0;) {
    auto id = ids[j];
    if (id >= experts) throw std::invalid_argument("invalid expert id");
    next[j] = head[id];
    head[id] = uint32_t(j);
    ++count[id];
  }
  ExpertPlan plan;
  for (auto n : count) {
    plan.tiles[0] += n / 4;
    plan.tiles[1] += (n % 4) / 2;
    plan.tiles[2] += n % 2;
  }
  std::array<unsigned, 3> cursor{0, plan.tiles[0] * 4, plan.tiles[0] * 4 + plan.tiles[1] * 2};
  for (uint32_t id = 0; id < experts; ++id) {
    uint32_t j = head[id];
    for (unsigned n = count[id]; n; ) {
      unsigned bin = n >= 4 ? 0 : n >= 2 ? 1 : 2;
      for (unsigned i = 0; i < ExpertPlan::widths[bin]; ++i) {
        order[cursor[bin]++] = j;
        j = next[j];
      }
      n -= ExpertPlan::widths[bin];
    }
  }
  return plan;
}

// The correction bias selects the experts but must NOT be included in the
// normalized mixture. The cache has no input into either calculation.
inline Selection route(const float *logits, const float *bias, float scale, float *weights) {
  std::array<float, experts> prob, score;
  std::array<uint32_t, experts> ids;
  std::iota(ids.begin(), ids.end(), 0u);
  for (auto i : ids) {
    prob[i] = 1.0f / (1.0f + std::exp(-logits[i]));
    score[i] = prob[i] + bias[i];
    if (!std::isfinite(score[i])) throw std::runtime_error("non-finite NemoChonk router score");
  }
  std::partial_sort(ids.begin(), ids.begin() + topK, ids.end(), [&](auto a, auto b) {
    return score[a] == score[b] ? a < b : score[a] > score[b];
  });
  Selection chosen;
  std::copy_n(ids.begin(), topK, chosen.begin());
  float sum = 0;
  for (auto id : chosen) sum += prob[id];
  for (unsigned j = 0; j < topK; ++j)
    weights[j] = prob[chosen[j]] / std::max(sum, 6.103515625e-5f) * scale;
  return chosen;
}

} // namespace eng::nemo
