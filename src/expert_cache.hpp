#pragma once

#include "checkpoint.hpp"
#include "vk.hpp"

#include <memory>
#include <span>

namespace eng {

// One model, one in-flight layer. The caller must fence the preceding expert
// dispatch before fetching a new set of addresses. Slots hold *both* matrices.
class ExpertCache {
public:
  ExpertCache(vk::Gpu &gpu, const sq::Checkpoint &ck, uint64_t budget, const std::string &backend);
  ~ExpertCache();
  ExpertCache(const ExpertCache &) = delete;
  ExpertCache &operator=(const ExpertCache &) = delete;
  uint32_t max_tokens() const { return slots_ / topK_; }
  void fetch(uint32_t layer, std::span<const uint32_t> ids, uint64_t *up, uint64_t *down);
  struct Stats {
    uint64_t hits = 0, misses = 0, bytes = 0, evictions = 0;
  } stats;

private:
  struct Reader;
  struct Layer;
  vk::Gpu &gpu_;
  std::unique_ptr<Reader> reader_;
  std::vector<Layer> layers_;
  uint32_t slots_ = 0, experts_ = 0, topK_ = 0;
  uint64_t clock_ = 0;
};

} // namespace eng
