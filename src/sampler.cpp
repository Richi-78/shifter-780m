#include "sampler.hpp"

#include <algorithm>
#include <cmath>

namespace eng {

uint32_t sample(std::span<const float> logits, const SampleParams &p, std::mt19937_64 &rng,
                const std::unordered_set<uint32_t> &seen) {
  const uint32_t n = uint32_t(logits.size());
  auto value = [&](uint32_t i) {
    float v = logits[i];
    if (p.presence != 0 && seen.count(i))
      v -= p.presence;
    return v;
  };
  if (p.temperature <= 0) {
    uint32_t best = 0;
    float bv = value(0);
    for (uint32_t i = 1; i < n; ++i)
      if (float v = value(i); v > bv)
        bv = v, best = i;
    return best;
  }
  uint32_t k = p.topK ? std::min(p.topK, n) : std::min<uint32_t>(n, 1024);
  std::vector<std::pair<float, uint32_t>> c(n);
  for (uint32_t i = 0; i < n; ++i)
    c[i] = {value(i), i};
  std::partial_sort(c.begin(), c.begin() + k, c.end(), [](auto &a, auto &b) {
    return a.first > b.first || (a.first == b.first && a.second < b.second);
  });
  c.resize(k);
  double mx = c[0].first, z = 0;
  std::vector<double> pr(k);
  for (uint32_t i = 0; i < k; ++i)
    z += pr[i] = std::exp((c[i].first - mx) / p.temperature);
  for (auto &v : pr)
    v /= z;
  uint32_t keep = k;
  if (p.topP < 1.0f) {
    double cum = 0;
    for (uint32_t i = 0; i < k; ++i)
      if ((cum += pr[i]) >= p.topP) {
        keep = i + 1;
        break;
      }
  }
  if (p.minP > 0)
    while (keep > 1 && pr[keep - 1] < p.minP * pr[0])
      --keep;
  std::uniform_real_distribution<double> u(0.0, 1.0);
  double total = 0;
  for (uint32_t i = 0; i < keep; ++i)
    total += pr[i];
  double r = u(rng) * total;
  for (uint32_t i = 0; i < keep; ++i)
    if ((r -= pr[i]) <= 0)
      return c[i].second;
  return c[keep - 1].second;
}

} // namespace eng
