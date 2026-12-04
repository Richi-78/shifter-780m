// Per-Layer N-gram Embedding (PLE / Engram) row hash oracle + SSD-backed GGUF reader.
// Hash algorithm directly mirrors qwen-780m/native/ple-hash.hpp (exact llama.cpp qwen4exp spec).
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <filesystem>
#include <functional>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace ple {

inline constexpr int32_t missing_token = -1;
inline constexpr int32_t max_ngram_size = 8;
inline constexpr int32_t max_heads = 64;

struct Params {
  int32_t ngramSize = 3;
  int32_t headsPerNgram = 8;
  std::vector<uint64_t> multipliers;
  std::vector<int64_t> headVocabSizes;
  std::vector<int64_t> headOffsets;
  int32_t eosToken = 248044;
  uint32_t headDim = 128;

  int32_t head_count() const noexcept {
    if (ngramSize < 2 || headsPerNgram < 1) return 0;
    int64_t n = int64_t(ngramSize - 1) * headsPerNgram;
    return n > max_heads ? 0 : int32_t(n);
  }
};

inline bool compute_rows(const Params &p, int32_t current,
                         const int32_t *previousOldestFirst,
                         int32_t *rows) noexcept {
  if (p.ngramSize < 2 || p.ngramSize > max_ngram_size || p.headsPerNgram < 1)
    return false;
  const int32_t nHeads = p.head_count();
  if (nHeads < 1 || int32_t(p.multipliers.size()) < p.ngramSize ||
      int32_t(p.headVocabSizes.size()) < nHeads ||
      int32_t(p.headOffsets.size()) < nHeads || !rows || !previousOldestFirst)
    return false;
  if (current < 0 || p.eosToken < 0) return false;

  const int32_t nPrev = p.ngramSize - 1;
  int32_t window[max_ngram_size] = {};
  window[0] = current;
  bool cut = false;
  for (int32_t s = 1; s < p.ngramSize; ++s) {
    const int32_t t = cut ? missing_token : previousOldestFirst[nPrev - s];
    if (t < 0 || t == p.eosToken) {
      cut = true;
      window[s] = p.eosToken;
    } else {
      window[s] = t;
    }
  }

  for (int32_t gram = 2; gram <= p.ngramSize; ++gram) {
    uint64_t mixed = uint64_t(window[0]) * p.multipliers[0];
    for (int32_t k = 1; k < gram; ++k)
      mixed ^= uint64_t(window[k]) * p.multipliers[k];
    const int32_t base = (gram - 2) * p.headsPerNgram;
    for (int32_t slot = 0; slot < p.headsPerNgram; ++slot) {
      const int32_t h = base + slot;
      const uint64_t vocab = uint64_t(p.headVocabSizes[h]);
      rows[h] = int32_t(int64_t(mixed % vocab) + p.headOffsets[h]);
    }
  }
  return true;
}

namespace detail {

inline float f16_to_f32(uint16_t h) noexcept {
  uint32_t sign = uint32_t(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x3FFu;
  uint32_t out;
  if (exp == 0) {
    if (mant == 0) out = sign;
    else {
      float f = std::ldexp(float(mant), -24);
      return (h & 0x8000u) ? -f : f;
    }
  } else if (exp == 31) {
    out = sign | 0x7F800000u | (mant << 13);
  } else {
    out = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float f;
  std::memcpy(&f, &out, 4);
  return f;
}

inline float bf16_to_f32(uint16_t h) noexcept {
  uint32_t u = uint32_t(h) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

// ggml IQ4_NL lookup table (16 non-linear levels)
inline constexpr int8_t kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

inline void pread_exact(int fd, void *buf, size_t n, uint64_t off) {
  size_t done = 0;
  while (done < n) {
    ssize_t r = ::pread(fd, static_cast<char *>(buf) + done, n - done, off_t(off + done));
    if (r < 0 && errno == EINTR) continue;
    if (r <= 0) throw std::runtime_error("PLE pread failed at offset " + std::to_string(off));
    done += size_t(r);
  }
}

inline void dequant_row(uint32_t ggmlType, const uint8_t *src, uint32_t k, float *dst) {
  if (ggmlType == 8u) { // Q8_0: 34 B / 32 vals
    const uint32_t nb = k / 32u;
    for (uint32_t b = 0; b < nb; ++b) {
      const uint8_t *blk = src + b * 34u;
      uint16_t dh;
      std::memcpy(&dh, blk, 2);
      float d = f16_to_f32(dh);
      const int8_t *qs = reinterpret_cast<const int8_t *>(blk + 2);
      for (uint32_t j = 0; j < 32u; ++j) dst[b * 32u + j] = d * float(qs[j]);
    }
    return;
  }
  if (ggmlType == 7u) { // Q5_1: 24 B / 32 vals (f16 d, f16 m, u32 qh, u8 qs[16])
    const uint32_t nb = k / 32u;
    for (uint32_t b = 0; b < nb; ++b) {
      const uint8_t *blk = src + b * 24u;
      uint16_t dh, mh;
      uint32_t qh;
      std::memcpy(&dh, blk, 2);
      std::memcpy(&mh, blk + 2, 2);
      std::memcpy(&qh, blk + 4, 4);
      float d = f16_to_f32(dh), m = f16_to_f32(mh);
      const uint8_t *qs = blk + 8;
      for (uint32_t j = 0; j < 16u; ++j) {
        uint8_t xh0 = uint8_t(((qh >> j) & 1u) << 4);
        uint8_t xh1 = uint8_t(((qh >> (j + 16u)) & 1u) << 4);
        int32_t x0 = int32_t((qs[j] & 0x0Fu) | xh0);
        int32_t x1 = int32_t((qs[j] >> 4) | xh1);
        dst[b * 32u + j] = float(x0) * d + m;
        dst[b * 32u + j + 16u] = float(x1) * d + m;
      }
    }
    return;
  }
  if (ggmlType == 20u) { // IQ4_NL: 18 B / 32 vals (f16 d, u8 qs[16])
    const uint32_t nb = k / 32u;
    for (uint32_t b = 0; b < nb; ++b) {
      const uint8_t *blk = src + b * 18u;
      uint16_t dh;
      std::memcpy(&dh, blk, 2);
      float d = f16_to_f32(dh);
      const uint8_t *qs = blk + 2;
      for (uint32_t j = 0; j < 16u; ++j) {
        dst[b * 32u + j] = d * float(kvalues_iq4nl[qs[j] & 0x0Fu]);
        dst[b * 32u + j + 16u] = d * float(kvalues_iq4nl[qs[j] >> 4]);
      }
    }
    return;
  }
  if (ggmlType == 30u) { // BF16
    const uint16_t *p = reinterpret_cast<const uint16_t *>(src);
    for (uint32_t i = 0; i < k; ++i) dst[i] = bf16_to_f32(p[i]);
    return;
  }
  if (ggmlType == 1u) { // F16
    const uint16_t *p = reinterpret_cast<const uint16_t *>(src);
    for (uint32_t i = 0; i < k; ++i) dst[i] = f16_to_f32(p[i]);
    return;
  }
  if (ggmlType == 0u) { // F32
    std::memcpy(dst, src, size_t(k) * 4u);
    return;
  }
  throw std::runtime_error("unsupported PLE engram ggml_type " + std::to_string(ggmlType));
}

inline size_t row_bytes(uint32_t ggmlType, uint32_t k) {
  switch (ggmlType) {
  case 0u: return size_t(k) * 4u;
  case 1u:
  case 30u: return size_t(k) * 2u;
  case 7u: return size_t(k / 32u) * 24u;
  case 8u: return size_t(k / 32u) * 34u;
  case 20u: return size_t(k / 32u) * 18u;
  default: throw std::runtime_error("unsupported PLE engram ggml_type " + std::to_string(ggmlType));
  }
}

} // namespace detail

// SSD-backed GGUF reader for per_layer_token_embd.weight.
class EngramTable {
public:
  EngramTable(const std::filesystem::path &path, const Params &params) : params_(params) {
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0)
      throw std::runtime_error("cannot open PLE engram file: " + path.string());
    struct stat st {};
    if (fstat(fd_, &st) != 0) {
      ::close(fd_);
      fd_ = -1;
      throw std::runtime_error("fstat failed for PLE engram file: " + path.string());
    }
    fileSize_ = uint64_t(st.st_size);
    parse_gguf_header();
    start_pool();
  }

  ~EngramTable() {
    stop_pool();
    if (fd_ >= 0) ::close(fd_);
  }
  EngramTable(const EngramTable &) = delete;
  EngramTable &operator=(const EngramTable &) = delete;

  uint32_t ggml_type() const { return type_; }
  uint64_t rows() const { return rows_; }
  uint32_t head_dim() const { return headDim_; }
  size_t row_bytes() const { return rowBytes_; }

  // Prefetch a single token's PLE embedding into the small ring cache using the persistent
  // parallel I/O pool (ideal for overlapping behind GPU MTP draft steps).
  void prefetch(uint32_t token, const int32_t prev2[2]) const {
    const uint32_t nHeads = uint32_t(params_.head_count());
    const uint32_t H = nHeads * headDim_;
    if (nHeads == 0 || H == 0) return;
    std::lock_guard<std::mutex> lk(callMtx_);
    for (const auto &e : cache_) {
      if (e.valid && e.tok == int32_t(token) && e.p0 == prev2[0] && e.p1 == prev2[1])
        return;
    }
    int32_t rowIds[max_heads];
    if (!compute_rows(params_, int32_t(token), prev2, rowIds))
      throw std::runtime_error("PLE compute_rows failed");
    auto &slot = cache_[cacheNext_++ & (kCacheSize - 1u)];
    slot.vec.resize(H);
    parallel_for_locked(nHeads, [&](size_t h) {
      uint8_t raw[256];
      uint64_t row = uint64_t(rowIds[h]);
      if (row >= rows_) throw std::runtime_error("PLE row out of range");
      detail::pread_exact(fd_, raw, rowBytes_, dataOffset_ + row * rowBytes_);
      detail::dequant_row(type_, raw, headDim_, slot.vec.data() + h * headDim_);
    });
    slot.tok = int32_t(token);
    slot.p0 = prev2[0];
    slot.p1 = prev2[1];
    slot.valid = true;
  }

  // Gather T tokens' PLE embeddings into dst [T, nHeads * headDim] FP32.
  // prev2[0] = token at pos0 - 2 (or missing_token), prev2[1] = token at pos0 - 1 (or missing_token).
  void gather(const uint32_t *tokens, uint32_t T, const int32_t prev2[2], float *dst) const {
    const uint32_t nHeads = uint32_t(params_.head_count());
    const uint32_t H = nHeads * headDim_;
    if (T == 0) return;

    std::lock_guard<std::mutex> lk(callMtx_);

    if (T <= 8) {
      // Fast parallel path for decode (T=1) / speculative verify (T=2..5):
      // check ring cache first, then issue all remaining unique rows concurrently via the pool.
      struct Job { uint32_t t, h; uint64_t row; };
      Job jobs[8u * max_heads];
      uint32_t nJobs = 0;
      int32_t rowIds[max_heads];
      bool missed[8] = {};
      int32_t prevHist[8][2];

      for (uint32_t t = 0; t < T; ++t) {
        int32_t prev[2] = {
            (t >= 2) ? int32_t(tokens[t - 2]) : (t == 1 ? prev2[1] : prev2[0]),
            (t >= 1) ? int32_t(tokens[t - 1]) : prev2[1]};
        prevHist[t][0] = prev[0];
        prevHist[t][1] = prev[1];
        float *out = dst + uint64_t(t) * H;
        bool hit = false;
        for (const auto &e : cache_) {
          if (e.valid && e.tok == int32_t(tokens[t]) && e.p0 == prev[0] && e.p1 == prev[1]) {
            std::memcpy(out, e.vec.data(), size_t(H) * 4u);
            hit = true;
            break;
          }
        }
        if (hit) continue;
        missed[t] = true;
        if (!compute_rows(params_, int32_t(tokens[t]), prev, rowIds))
          throw std::runtime_error("PLE compute_rows failed");
        for (uint32_t h = 0; h < nHeads; ++h) {
          uint64_t row = uint64_t(rowIds[h]);
          if (row >= rows_) throw std::runtime_error("PLE row out of range");
          jobs[nJobs++] = {t, h, row};
        }
      }
      if (nJobs > 0) {
        std::sort(jobs, jobs + nJobs,
                  [](const Job &a, const Job &b) { return a.row < b.row; });
        parallel_for_locked(nJobs, [&](size_t idx) {
          uint8_t raw[256];
          const Job &j = jobs[idx];
          detail::pread_exact(fd_, raw, rowBytes_, dataOffset_ + j.row * rowBytes_);
          detail::dequant_row(type_, raw, headDim_,
                              dst + uint64_t(j.t) * H + uint64_t(j.h) * headDim_);
        });
        for (uint32_t t = 0; t < T; ++t) {
          if (!missed[t]) continue;
          auto &slot = cache_[cacheNext_++ & (kCacheSize - 1u)];
          slot.vec.assign(dst + uint64_t(t) * H, dst + uint64_t(t + 1u) * H);
          slot.tok = int32_t(tokens[t]);
          slot.p0 = prevHist[t][0];
          slot.p1 = prevHist[t][1];
          slot.valid = true;
        }
      }
      return;
    }

    // Batched prefill path: compute all row IDs, deduplicate unique rows,
    // pread unique rows concurrently across NVMe queues via persistent pool, then scatter-dequant.
    std::vector<int32_t> allRows(uint64_t(T) * nHeads);
    for (uint32_t t = 0; t < T; ++t) {
      int32_t prev[2] = {
          (t >= 2) ? int32_t(tokens[t - 2]) : (t == 1 ? prev2[1] : prev2[0]),
          (t >= 1) ? int32_t(tokens[t - 1]) : prev2[1]};
      if (!compute_rows(params_, int32_t(tokens[t]), prev, &allRows[uint64_t(t) * nHeads]))
        throw std::runtime_error("PLE compute_rows failed");
    }

    std::unordered_map<int32_t, uint32_t> uniqMap;
    uniqMap.reserve(allRows.size());
    std::vector<int32_t> uniqRows;
    uniqRows.reserve(allRows.size());
    std::vector<uint32_t> slotOf(allRows.size());
    for (size_t i = 0; i < allRows.size(); ++i) {
      int32_t r = allRows[i];
      auto [it, ins] = uniqMap.emplace(r, uint32_t(uniqRows.size()));
      if (ins) uniqRows.push_back(r);
      slotOf[i] = it->second;
    }

    const size_t nUniq = uniqRows.size();
    // Sort unique rows by ascending file offset for better NVMe/page-cache locality.
    std::vector<uint32_t> order(nUniq);
    for (size_t u = 0; u < nUniq; ++u) order[u] = uint32_t(u);
    std::sort(order.begin(), order.end(),
              [&](uint32_t a, uint32_t b) { return uniqRows[a] < uniqRows[b]; });

    std::vector<float> uniqFloats(nUniq * headDim_);
    parallel_for_locked(nUniq, [&](size_t idx) {
      uint8_t raw[256];
      uint32_t u = order[idx];
      uint64_t row = uint64_t(uniqRows[u]);
      if (row >= rows_) throw std::runtime_error("PLE row out of range");
      detail::pread_exact(fd_, raw, rowBytes_, dataOffset_ + row * rowBytes_);
      detail::dequant_row(type_, raw, headDim_, &uniqFloats[uint64_t(u) * headDim_]);
    });

    for (uint32_t t = 0; t < T; ++t) {
      float *out = dst + uint64_t(t) * H;
      for (uint32_t h = 0; h < nHeads; ++h) {
        uint32_t u = slotOf[uint64_t(t) * nHeads + h];
        std::memcpy(out + uint64_t(h) * headDim_, &uniqFloats[uint64_t(u) * headDim_],
                    size_t(headDim_) * 4u);
      }
    }
  }

private:
  void parse_gguf_header() {
    std::vector<uint8_t> hdr(64 * 1024);
    size_t toRead = size_t(std::min<uint64_t>(hdr.size(), fileSize_));
    detail::pread_exact(fd_, hdr.data(), toRead, 0);
    const uint8_t *p = hdr.data(), *end = hdr.data() + toRead;
    auto get_u32 = [&]() {
      uint32_t v;
      if (p + 4 > end) throw std::runtime_error("truncated engram GGUF");
      std::memcpy(&v, p, 4);
      p += 4;
      return v;
    };
    auto get_u64 = [&]() {
      uint64_t v;
      if (p + 8 > end) throw std::runtime_error("truncated engram GGUF");
      std::memcpy(&v, p, 8);
      p += 8;
      return v;
    };
    auto get_str = [&]() {
      uint64_t n = get_u64();
      if (p + n > end) throw std::runtime_error("truncated engram GGUF string");
      std::string s(reinterpret_cast<const char *>(p), n);
      p += n;
      return s;
    };
    auto skip = [&](auto &self, uint32_t kind) -> void {
      static const int sz[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
      if (kind == 8) (void)get_str();
      else if (kind == 9) {
        uint32_t sub = get_u32();
        uint64_t n = get_u64();
        for (uint64_t i = 0; i < n; ++i) self(self, sub);
      } else if (kind < 13) {
        p += sz[kind];
      } else {
        throw std::runtime_error("bad engram GGUF kv type");
      }
    };
    if (std::memcmp(p, "GGUF", 4) != 0) throw std::runtime_error("engram file is not GGUF");
    p += 4;
    if (get_u32() != 3) throw std::runtime_error("engram GGUF v3 required");
    uint64_t nt = get_u64(), nf = get_u64();
    for (uint64_t i = 0; i < nf; ++i) {
      (void)get_str();
      skip(skip, get_u32());
    }
    bool found = false;
    uint64_t tOff = 0;
    for (uint64_t i = 0; i < nt; ++i) {
      std::string name = get_str();
      uint32_t nd = get_u32();
      std::vector<uint64_t> ne(nd);
      for (uint32_t d = 0; d < nd; ++d) ne[d] = get_u64();
      uint32_t gt = get_u32();
      uint64_t off = get_u64();
      if (name == "per_layer_token_embd.weight") {
        found = true;
        headDim_ = uint32_t(ne[0]);
        rows_ = ne[1];
        type_ = gt;
        tOff = off;
      }
    }
    if (!found) throw std::runtime_error("per_layer_token_embd.weight not found in engram GGUF");
    if (headDim_ != params_.headDim)
      throw std::runtime_error("engram head_dim mismatch");
    uint64_t dataStart = (uint64_t(p - hdr.data()) + 31u) / 32u * 32u;
    dataOffset_ = dataStart + tOff;
    rowBytes_ = detail::row_bytes(type_, headDim_);
    if (dataOffset_ + rows_ * rowBytes_ > fileSize_)
      throw std::runtime_error("engram file truncated");
  }

  void start_pool() {
    workers_.reserve(kWorkers);
    for (uint32_t w = 0; w < kWorkers; ++w) {
      workers_.emplace_back([this, w]() {
        uint64_t seenGen = 0;
        for (;;) {
          {
            std::unique_lock<std::mutex> lk(poolMtx_);
            cvWork_.wait(lk, [&] { return stop_ || (gen_ != seenGen && w < activeWorkers_); });
            if (stop_) return;
            seenGen = gen_;
          }
          try {
            for (;;) {
              size_t idx = nextIdx_.fetch_add(1, std::memory_order_relaxed);
              if (idx >= jobCount_) break;
              jobFn_(idx);
            }
          } catch (...) {
            std::lock_guard<std::mutex> elk(errMtx_);
            if (!jobErr_) jobErr_ = std::current_exception();
          }
          if (doneWorkers_.fetch_add(1, std::memory_order_acq_rel) + 1u == activeWorkers_) {
            std::lock_guard<std::mutex> lk(poolMtx_);
            cvDone_.notify_one();
          }
        }
      });
    }
  }

  void stop_pool() {
    {
      std::lock_guard<std::mutex> lk(poolMtx_);
      stop_ = true;
    }
    cvWork_.notify_all();
    for (auto &th : workers_)
      if (th.joinable()) th.join();
    workers_.clear();
  }

  void parallel_for_locked(size_t count, const std::function<void(size_t)> &fn) const {
    if (count == 0) return;
    if (count == 1 || workers_.empty()) {
      for (size_t i = 0; i < count; ++i) fn(i);
      return;
    }
    const uint32_t nw = uint32_t(std::min<size_t>(workers_.size(), count - 1u));
    jobFn_ = fn;
    jobCount_ = count;
    jobErr_ = nullptr;
    nextIdx_.store(0, std::memory_order_relaxed);
    doneWorkers_.store(0, std::memory_order_relaxed);
    {
      std::lock_guard<std::mutex> lk(poolMtx_);
      activeWorkers_ = nw;
      ++gen_;
    }
    cvWork_.notify_all();
    try {
      for (;;) {
        size_t idx = nextIdx_.fetch_add(1, std::memory_order_relaxed);
        if (idx >= count) break;
        fn(idx);
      }
    } catch (...) {
      std::lock_guard<std::mutex> elk(errMtx_);
      if (!jobErr_) jobErr_ = std::current_exception();
    }
    {
      std::unique_lock<std::mutex> lk(poolMtx_);
      cvDone_.wait(lk, [&] { return doneWorkers_.load(std::memory_order_acquire) == nw; });
      activeWorkers_ = 0;
    }
    jobFn_ = nullptr;
    if (jobErr_) {
      auto err = jobErr_;
      jobErr_ = nullptr;
      std::rethrow_exception(err);
    }
  }

  static constexpr uint32_t kWorkers = 15;
  static constexpr uint32_t kCacheSize = 8;
  struct CacheEntry {
    bool valid = false;
    int32_t tok = -1, p0 = -1, p1 = -1;
    std::vector<float> vec;
  };

  Params params_;
  int fd_ = -1;
  uint64_t fileSize_ = 0;
  uint64_t dataOffset_ = 0;
  uint64_t rows_ = 0;
  uint32_t headDim_ = 0;
  uint32_t type_ = 0;
  size_t rowBytes_ = 0;

  mutable std::mutex callMtx_;
  mutable std::array<CacheEntry, kCacheSize> cache_;
  mutable uint32_t cacheNext_ = 0;

  std::vector<std::thread> workers_;
  mutable std::mutex poolMtx_;
  mutable std::mutex errMtx_;
  mutable std::condition_variable cvWork_;
  mutable std::condition_variable cvDone_;
  mutable uint64_t gen_ = 0;
  mutable uint32_t activeWorkers_ = 0;
  mutable bool stop_ = false;
  mutable std::atomic<size_t> nextIdx_{0};
  mutable std::atomic<uint32_t> doneWorkers_{0};
  mutable size_t jobCount_ = 0;
  mutable std::function<void(size_t)> jobFn_;
  mutable std::exception_ptr jobErr_;
};

} // namespace ple
