#include "expert_cache.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>
#ifdef WITH_URING
#include <liburing.h>
#endif

namespace eng {
namespace {
constexpr uint32_t slabSlots = 16;
constexpr size_t page = 4096;
size_t round_page(size_t n) { return (n + page - 1) & ~(page - 1); }
struct Read {
  size_t offset, size;
  uint8_t *dst;
};
} // namespace

// O_DIRECT needs aligned file offsets, lengths and pinnable user memory. A
// mapped Vulkan allocation need not be pinnable by the block driver, so use a
// bounded, reusable staging area for a single top-k, not a second cache.
struct ExpertCache::Reader {
  int fd; // borrowed from the checkpoint
  std::vector<Read> reads;
#ifdef WITH_URING
  int direct = -1;
  io_uring ring{};
  size_t stride = 0;
  std::unique_ptr<uint8_t, decltype(&std::free)> stage{nullptr, &std::free};
#endif
  bool automatic;
  Reader(int file, const std::string &backend, uint32_t maxReads, size_t maxBytes)
      : fd(file), automatic(backend == "auto") {
    if (!automatic && backend != "pread" && backend != "io_uring")
      throw sq::Error("--io-backend must be auto, pread or io_uring");
    reads.reserve(maxReads);
    if (backend == "pread") return;
#ifdef WITH_URING
    stride = round_page(maxBytes + page - 1);
    stage.reset(static_cast<uint8_t *>(std::aligned_alloc(page, stride * maxReads)));
    if (!stage) throw std::bad_alloc();
    // Reopen the very same inode without changing the mmap fd's flags.
    direct = ::open(("/proc/self/fd/" + std::to_string(fd)).c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
    int rc = direct < 0 ? -errno : io_uring_queue_init(maxReads, &ring, 0);
    if (rc < 0) {
      if (direct >= 0) ::close(direct);
      direct = -1;
      stage.reset();
      unavailable(std::strerror(-rc));
    }
#else
    (void)maxBytes;
    unavailable("built without liburing");
#endif
  }
  void unavailable(const char *reason) const {
    if (!automatic) throw sq::Error(std::string("expert io_uring: ") + reason);
    std::fprintf(stderr, "experts: io_uring unavailable (%s); using pread\n", reason);
  }
  const char *name() const {
#ifdef WITH_URING
    if (direct >= 0) return "io_uring + O_DIRECT";
#endif
    return "pread";
  }
  ~Reader() { close_ring(); }
  void close_ring() {
#ifdef WITH_URING
    if (direct >= 0) {
      io_uring_queue_exit(&ring);
      ::close(direct);
      direct = -1;
      stage.reset();
    }
#endif
  }
#ifdef WITH_URING
  int read_batch() {
    for (size_t i = 0; i < reads.size(); ++i) {
      auto &r = reads[i];
      auto *sqe = io_uring_get_sqe(&ring);
      if (!sqe) return -ENOSPC;
      size_t skip = r.offset % page;
      io_uring_prep_read(sqe, direct, stage.get() + i * stride, round_page(skip + r.size), r.offset - skip);
      io_uring_sqe_set_data64(sqe, i);
    }
    size_t sent = 0;
    int error = 0;
    while (sent < reads.size()) {
      int n = io_uring_submit(&ring);
      if (n == -EINTR) continue;
      if (n <= 0) {
        error = n ? n : -EIO;
        break;
      }
      sent += n;
    }
    // Drain every submitted read before freeing/reusing its staging pages,
    // even if an earlier completion failed or the submission was partial.
    for (size_t done = 0; done < sent; ++done) {
      io_uring_cqe *cqe;
      int rc;
      do rc = io_uring_wait_cqe(&ring, &cqe); while (rc == -EINTR);
      if (rc < 0) return rc;
      const size_t i = io_uring_cqe_get_data64(cqe);
      const auto &r = reads.at(i);
      const size_t skip = r.offset % page;
      const int got = cqe->res;
      io_uring_cqe_seen(&ring, cqe);
      if (got < 0 || size_t(got) < skip + r.size) error = got < 0 ? got : -EIO;
      if (!error) std::memcpy(r.dst, stage.get() + i * stride + skip, r.size);
    }
    return error;
  }
#endif
  void run() {
    if (reads.empty()) return;
#ifdef WITH_URING
    if (direct >= 0) {
      const int rc = read_batch();
      if (!rc) return;
      close_ring();
      unavailable(std::strerror(-rc)); // auto retries the entire batch, never publishes partial slots
    }
#endif
    for (auto r : reads) {
      while (r.size) {
        ssize_t got = ::pread(fd, r.dst, r.size, r.offset);
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) throw sq::Error(got ? std::string("expert pread: ") + std::strerror(errno) : "short expert read");
        r.offset += got;
        r.dst += got;
        r.size -= got;
      }
    }
  }
};

struct ExpertCache::Layer {
  struct Matrix { size_t fileOffset, bytes; } up{}, down{};
  struct Slot { uint32_t id = UINT32_MAX; uint64_t stamp = 0; };
  size_t stride = 0;
  std::vector<vk::Buffer> slabs;
  std::vector<Slot> slots;
};

ExpertCache::ExpertCache(vk::Gpu &gpu, const sq::Checkpoint &ck, uint64_t budget, const std::string &backend)
    : gpu_(gpu), layers_(ck.config().layers) {
  const auto &c = ck.config();
  experts_ = c.experts;
  topK_ = c.topK;
  int file = -1;
  uint64_t perSlot = 0;
  size_t largest = 0;
  for (uint32_t i = 0; i < c.layers; ++i) {
    if (!c.expertWidths[i]) continue;
    auto locate = [&](const char *part) {
      auto t = ck.tensor("blk." + std::to_string(i) + ".ffn_" + part + "_exps.weight");
      int fd;
      size_t offset;
      if (!ck.shard_locate(t.data, fd, offset) || (file != -1 && file != fd) || t.size % c.experts)
        throw sq::Error("expert cache needs contiguous stacks from one GGUF");
      file = fd;
      const size_t bytes = t.size / c.experts;
      largest = std::max(largest, bytes);
      return Layer::Matrix{offset, bytes};
    };
    auto &l = layers_[i];
    l.up = locate("up");
    l.down = locate("down");
    l.stride = round_page(l.up.bytes + l.down.bytes);
    perSlot += l.stride;
  }
  if (!perSlot || budget / perSlot < c.topK) throw sq::Error("expert cache too small for one top-k per layer");
  slots_ = uint32_t(std::min<uint64_t>(c.experts, budget / perSlot));
  for (auto &l : layers_) if (l.stride) {
    l.slots.reserve(slots_);
    l.slabs.reserve((slots_ + slabSlots - 1) / slabSlots);
  }
  reader_ = std::make_unique<Reader>(file, backend, c.topK * 2, largest);
  std::fprintf(stderr, "experts: %s, LRU %u slots/layer, %.2f GiB max (on demand)\n",
               reader_->name(), slots_, double(perSlot * slots_) / (1ull << 30));
}

ExpertCache::~ExpertCache() {
  for (auto &l : layers_) for (auto &b : l.slabs) gpu_.free(b);
  if (stats.hits + stats.misses)
    std::fprintf(stderr, "experts: %.1f%% hits, %llu misses, %llu evictions, %.2f MiB read (payload)\n",
                 100.0 * stats.hits / (stats.hits + stats.misses), (unsigned long long)stats.misses,
                 (unsigned long long)stats.evictions, double(stats.bytes) / (1u << 20));
}

void ExpertCache::fetch(uint32_t layer, std::span<const uint32_t> ids, uint64_t *up, uint64_t *down) {
  auto &l = layers_.at(layer);
  if (!l.stride || ids.empty() || ids.size() > slots_ || ids.size() % topK_)
    throw sq::Error("invalid expert cache request");
  // Pin the entire batch, sharing a single slot when tokens agree on an expert.
  std::vector<uint32_t> first(experts_, UINT32_MAX);
  for (size_t j = 0; j < ids.size(); ++j) {
    if (ids[j] >= experts_ || std::find(ids.begin() + (j / topK_) * topK_, ids.begin() + j, ids[j]) != ids.begin() + j)
      throw sq::Error("invalid or duplicate expert id");
  }
  ++clock_;
  auto &reads = reader_->reads;
  reads.clear();
  std::vector<uint32_t> indices(ids.size(), UINT32_MAX);
  // Pin all hits first: an early miss may otherwise evict a later hit.
  for (size_t j = 0; j < ids.size(); ++j) {
    auto &original = first[ids[j]];
    if (original != UINT32_MAX) {
      ++stats.hits;
      continue;
    }
    original = uint32_t(j);
    for (uint32_t s = 0; s < l.slots.size(); ++s) {
      if (l.slots[s].id != ids[j]) continue;
      indices[j] = s;
      l.slots[s].stamp = clock_;
      ++stats.hits;
      break;
    }
  }
  for (size_t j = 0; j < ids.size(); ++j) {
    auto &s = indices[j];
    if (first[ids[j]] != j) s = indices[first[ids[j]]];
    const bool miss = s == UINT32_MAX;
    if (miss) {
      ++stats.misses;
      if (l.slots.size() < slots_) {
        s = uint32_t(l.slots.size());
        if (s % slabSlots == 0)
          l.slabs.push_back(gpu_.alloc_shared(l.stride * std::min(slabSlots, slots_ - s), "expert cache"));
        l.slots.emplace_back();
      } else {
        auto it = std::min_element(l.slots.begin(), l.slots.end(),
                                   [](const auto &a, const auto &b) { return a.stamp < b.stamp; });
        s = uint32_t(it - l.slots.begin());
        ++stats.evictions;
      }
      l.slots[s] = {UINT32_MAX, clock_};
    }
    auto &buf = l.slabs[s / slabSlots];
    const size_t off = (s % slabSlots) * l.stride;
    up[j] = buf.address + off;
    down[j] = up[j] + l.up.bytes;
    if (miss) {
      auto *dst = static_cast<uint8_t *>(buf.map) + off;
      reads.push_back({l.up.fileOffset + ids[j] * l.up.bytes, l.up.bytes, dst});
      reads.push_back({l.down.fileOffset + ids[j] * l.down.bytes, l.down.bytes, dst + l.up.bytes});
      stats.bytes += l.up.bytes + l.down.bytes;
      // Keep direct I/O staging bounded to a single top-k even on cold batches.
      if (reads.size() == 2 * topK_) {
        reader_->run();
        reads.clear();
      }
    }
  }
  reader_->run();
  for (size_t j = 0; j < ids.size(); ++j) l.slots[indices[j]].id = ids[j];
}

} // namespace eng
