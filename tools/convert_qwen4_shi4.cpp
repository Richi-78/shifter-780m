// Fit & quantize Qwen4-35B-A3B (single or multi-shard GGUF, BF16 / Q8_0 / F16 / F32)
// into Shifter SHI4-G8 (H512) for routed MoE experts and INT8 per-output-channel
// for dense projections (GDN, QSA, shared experts, HC mixers, PLE, embed, lm_head, MTP).
//
//   convert_qwen4_shi4 --gguf SHARD1.gguf [--gguf SHARD2.gguf ...] --out PARTS_DIR
//                      [--layers 0-40] [--hadamard 512] [--spv build/spv]
//
// Outputs raw part files + manifest.json for tools/pack_qwen4_shi4.py.
#include "../src/vk_fit.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

enum GgmlType : uint32_t {
  T_F32 = 0,
  T_F16 = 1,
  T_Q8_0 = 8,
  T_BF16 = 30,
};

uint16_t f32_to_bf16(float x) {
  uint32_t u;
  std::memcpy(&u, &x, 4);
  uint32_t r = u + 0x7FFFu + ((u >> 16) & 1u);
  return uint16_t(r >> 16);
}

float bf16_to_f32(uint16_t h) {
  uint32_t u = uint32_t(h) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

float f16_to_f32(uint16_t h) {
  uint32_t sign = uint32_t(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x3FFu;
  uint32_t out;
  if (exp == 0) {
    if (mant == 0) {
      out = sign;
    } else {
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

std::size_t row_byte_size(uint32_t type, uint64_t k) {
  switch (type) {
  case T_F32: return k * 4;
  case T_F16: return k * 2;
  case T_BF16: return k * 2;
  case T_Q8_0: return (k / 32) * 34;
  default: throw std::runtime_error("unsupported ggml_type " + std::to_string(type));
  }
}

void dequant_row(uint32_t type, const uint8_t *src, uint64_t k, float *dst) {
  if (type == T_F32) {
    std::memcpy(dst, src, k * 4);
    return;
  }
  if (type == T_F16) {
    const uint16_t *p = reinterpret_cast<const uint16_t *>(src);
    for (uint64_t i = 0; i < k; ++i) dst[i] = f16_to_f32(p[i]);
    return;
  }
  if (type == T_BF16) {
    const uint16_t *p = reinterpret_cast<const uint16_t *>(src);
    for (uint64_t i = 0; i < k; ++i) dst[i] = bf16_to_f32(p[i]);
    return;
  }
  if (type == T_Q8_0) {
    const uint64_t nb = k / 32;
    for (uint64_t b = 0; b < nb; ++b) {
      const uint8_t *blk = src + b * 34;
      uint16_t dh;
      std::memcpy(&dh, blk, 2);
      float d = f16_to_f32(dh);
      const int8_t *qs = reinterpret_cast<const int8_t *>(blk + 2);
      for (int j = 0; j < 32; ++j) dst[b * 32 + j] = d * float(qs[j]);
    }
    return;
  }
  throw std::runtime_error("unsupported ggml_type " + std::to_string(type));
}

struct GgufTensor {
  std::vector<uint64_t> ne;
  uint32_t type = 0;
  uint64_t offset = 0;
  uint32_t shard = 0;
};

struct Shard {
  int fd = -1;
  const uint8_t *base = nullptr;
  std::size_t size = 0;
  std::size_t dataStart = 0;
  ~Shard() {
    if (base) ::munmap(const_cast<uint8_t *>(base), size);
    if (fd >= 0) ::close(fd);
  }
};

class MultiGgufReader {
public:
  explicit MultiGgufReader(const std::vector<fs::path> &paths) {
    for (uint32_t s = 0; s < paths.size(); ++s) {
      auto sh = std::make_unique<Shard>();
      sh->fd = ::open(paths[s].c_str(), O_RDONLY);
      if (sh->fd < 0) throw std::runtime_error("cannot open " + paths[s].string());
      struct stat st {};
      fstat(sh->fd, &st);
      sh->size = std::size_t(st.st_size);
      void *m = ::mmap(nullptr, sh->size, PROT_READ, MAP_SHARED, sh->fd, 0);
      if (m == MAP_FAILED) throw std::runtime_error("mmap failed for " + paths[s].string());
      sh->base = static_cast<const uint8_t *>(m);
      parse_shard(*sh, s);
      shards_.push_back(std::move(sh));
    }
  }

  bool has(const std::string &name) const { return tensors_.count(name) != 0; }
  const GgufTensor &info(const std::string &name) const { return tensors_.at(name); }
  const uint8_t *ptr(const GgufTensor &t) const {
    const auto &sh = *shards_.at(t.shard);
    return sh.base + sh.dataStart + t.offset;
  }

  void read_row(const std::string &name, uint64_t row, float *dst) const {
    const auto &t = info(name);
    const uint64_t K = t.ne[0];
    const std::size_t rb = row_byte_size(t.type, K);
    dequant_row(t.type, ptr(t) + row * rb, K, dst);
  }

  std::vector<float> read_f32_all(const std::string &name) const {
    const auto &t = info(name);
    uint64_t n = 1;
    for (auto d : t.ne) n *= d;
    std::vector<float> out(n);
    const uint64_t K = t.ne[0];
    const uint64_t rows = n / K;
    const std::size_t rb = row_byte_size(t.type, K);
    const uint8_t *src = ptr(t);
    for (uint64_t r = 0; r < rows; ++r) dequant_row(t.type, src + r * rb, K, out.data() + r * K);
    return out;
  }

  uint32_t block_count() const { return blockCount_; }
  uint32_t nextn_layers() const { return nextnLayers_; }
  uint32_t hidden() const { return hidden_; }
  uint32_t heads() const { return heads_; }
  uint32_t kv_heads() const { return kvHeads_; }
  uint32_t head_dim() const { return headDim_; }
  uint32_t experts() const { return experts_; }
  uint32_t expert_ff() const { return expertFf_; }
  uint32_t shared_ff() const { return sharedFf_; }
  uint32_t hc_count() const { return hcCount_; }
  uint32_t hc_lowrank() const { return hcLowrank_; }
  uint32_t full_attn_interval() const { return fullAttnInterval_; }

private:
  void parse_shard(Shard &sh, uint32_t shardIdx) {
    const uint8_t *p = sh.base, *end = sh.base + sh.size;
    auto get_u32 = [&]() {
      uint32_t v;
      if (p + 4 > end) throw std::runtime_error("truncated GGUF");
      std::memcpy(&v, p, 4);
      p += 4;
      return v;
    };
    auto get_u64 = [&]() {
      uint64_t v;
      if (p + 8 > end) throw std::runtime_error("truncated GGUF");
      std::memcpy(&v, p, 8);
      p += 8;
      return v;
    };
    auto get_str = [&]() {
      uint64_t n = get_u64();
      if (p + n > end) throw std::runtime_error("truncated GGUF string");
      std::string s(reinterpret_cast<const char *>(p), n);
      p += n;
      return s;
    };
    std::function<void(uint32_t)> skip = [&](uint32_t kind) {
      static const int sz[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
      if (kind == 8) (void)get_str();
      else if (kind == 9) {
        uint32_t sub = get_u32();
        uint64_t n = get_u64();
        for (uint64_t i = 0; i < n; ++i) skip(sub);
      } else if (kind < 13) {
        p += sz[kind];
      } else {
        throw std::runtime_error("bad GGUF kv type");
      }
    };
    if (std::memcmp(p, "GGUF", 4) != 0) throw std::runtime_error("not a GGUF file");
    p += 4;
    if (get_u32() != 3) throw std::runtime_error("GGUF v3 required");
    uint64_t nt = get_u64(), nf = get_u64();
    for (uint64_t i = 0; i < nf; ++i) {
      std::string k = get_str();
      uint32_t kind = get_u32();
      if (kind == 4) {
        uint32_t v = get_u32();
        if (k == "qwen4exp.block_count") blockCount_ = v;
        else if (k == "qwen4exp.nextn_predict_layers") nextnLayers_ = v;
        else if (k == "qwen4exp.embedding_length") hidden_ = v;
        else if (k == "qwen4exp.attention.head_count") heads_ = v;
        else if (k == "qwen4exp.attention.head_count_kv") kvHeads_ = v;
        else if (k == "qwen4exp.attention.key_length") headDim_ = v;
        else if (k == "qwen4exp.expert_count") experts_ = v;
        else if (k == "qwen4exp.expert_feed_forward_length") expertFf_ = v;
        else if (k == "qwen4exp.expert_shared_feed_forward_length") sharedFf_ = v;
        else if (k == "qwen4exp.hyper_connection.count") hcCount_ = v;
        else if (k == "qwen4exp.hyper_connection.low_rank") hcLowrank_ = v;
        else if (k == "qwen4exp.full_attention_interval") fullAttnInterval_ = v;
      } else {
        skip(kind);
      }
    }
    for (uint64_t i = 0; i < nt; ++i) {
      std::string name = get_str();
      uint32_t nd = get_u32();
      GgufTensor t;
      t.ne.resize(nd);
      for (uint32_t d = 0; d < nd; ++d) t.ne[d] = get_u64();
      t.type = get_u32();
      t.offset = get_u64();
      t.shard = shardIdx;
      tensors_[name] = std::move(t);
    }
    sh.dataStart = (std::size_t(p - sh.base) + 31) / 32 * 32;
  }

  std::vector<std::unique_ptr<Shard>> shards_;
  std::map<std::string, GgufTensor> tensors_;
  uint32_t blockCount_ = 41, nextnLayers_ = 1, hidden_ = 2048;
  uint32_t heads_ = 16, kvHeads_ = 2, headDim_ = 256;
  uint32_t experts_ = 256, expertFf_ = 512, sharedFf_ = 512;
  uint32_t hcCount_ = 4, hcLowrank_ = 256, fullAttnInterval_ = 4;
};

std::vector<float> signs_for(uint32_t K, uint64_t seed) {
  std::mt19937_64 rng(seed * 0x9E3779B97F4A7C15ull + K);
  std::vector<float> s(K);
  for (auto &v : s) v = (rng() & 1) ? 1.0f : -1.0f;
  return s;
}

void write_file(const fs::path &p, const void *d, std::size_t n) {
  std::ofstream o(p, std::ios::binary);
  o.write(static_cast<const char *>(d), std::streamsize(n));
  if (!o) throw std::runtime_error("write failed: " + p.string());
}

// Encode a matrix whose N rows of width K are produced by `getRow(r, dst)`.
void encode_i8_rows(uint64_t N, uint64_t K,
                    const std::function<void(uint64_t, float *)> &getRow,
                    const std::string &outName, const std::string &srcDesc,
                    const fs::path &outDir, json &manifest) {
  if (manifest.contains(outName)) return;
  auto t0 = std::chrono::steady_clock::now();
  std::vector<int8_t> codes(N * K);
  std::vector<uint16_t> so(N), si(K, f32_to_bf16(1.0f));
  std::vector<float> row(K);
  double lossAll = 0.0, normAll = 0.0;

  for (uint64_t n = 0; n < N; ++n) {
    getRow(n, row.data());
    float peak = 0.0f;
    for (uint64_t k = 0; k < K; ++k) peak = std::max(peak, std::abs(row[k]));
    uint16_t s_bf = f32_to_bf16(std::max(peak / 127.0f, 1e-30f));
    float s = bf16_to_f32(s_bf);
    float inv_s = 1.0f / s;
    so[n] = s_bf;
    for (uint64_t k = 0; k < K; ++k) {
      long q = std::lrint(double(row[k]) * double(inv_s));
      q = std::clamp(q, -127L, 127L);
      codes[n * K + k] = int8_t(q);
      double rec = double(q) * double(s);
      double d = double(row[k]) - rec;
      lossAll += d * d;
      normAll += double(row[k]) * double(row[k]);
    }
  }
  write_file(outDir / (outName + ".i8"), codes.data(), codes.size());
  write_file(outDir / (outName + ".so"), so.data(), so.size() * 2);
  write_file(outDir / (outName + ".si"), si.data(), si.size() * 2);
  double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  double rel = std::sqrt(lossAll / std::max(normAll, 1e-30));
  manifest[outName] = {
      {"shape", {N, K}},
      {"segments", {{{"begin", 0}, {"end", N}, {"scale_index", 0}, {"part", "all"}}}},
      {"rel_error", rel},
      {"codec", "int8-channel-v1"},
      {"src", srcDesc},
      {"seconds", sec},
  };
  std::printf("%-42s %6llu x %4llu  [I8]       rel err %.4f  %.2f s\n", outName.c_str(),
              (unsigned long long)N, (unsigned long long)K, rel, sec);
  std::fflush(stdout);
}

void fwht_blocks(float *x, uint64_t K, uint32_t blk) {
  const float invSqrt = 1.0f / std::sqrt(float(blk));
  for (uint64_t off = 0; off < K; off += blk) {
    float *v = x + off;
    for (uint32_t h = 1; h < blk; h <<= 1) {
      for (uint32_t i = 0; i < blk; i += 2 * h) {
        for (uint32_t j = 0; j < h; ++j) {
          float a = v[i + j], b = v[i + j + h];
          v[i + j] = a + b;
          v[i + j + h] = a - b;
        }
      }
    }
    for (uint32_t i = 0; i < blk; ++i) v[i] *= invSqrt;
  }
}

void encode_sq6_tensor(const MultiGgufReader &gguf, const std::string &srcName,
                       const std::string &outName, uint32_t hadamardBlock,
                       uint32_t nThreads, const fs::path &outDir, json &manifest) {
  if (manifest.contains(outName)) return;
  auto t0 = std::chrono::steady_clock::now();
  const auto &info = gguf.info(srcName);
  const uint64_t K = info.ne[0], N = info.ne[1];
  if ((K % 32) != 0 || (K % hadamardBlock) != 0)
    throw std::runtime_error("encode_sq6_tensor: K not divisible by 32/hadamardBlock");
  const uint8_t *src = gguf.ptr(info);
  const std::size_t rb = row_byte_size(info.type, K);
  const uint64_t rowBytesSq6 = (K / 32) * 25;

  auto signs = signs_for(uint32_t(K), 1);
  std::vector<uint8_t> codes(N * rowBytesSq6);
  std::vector<uint16_t> so(N), si(K, f32_to_bf16(1.0f)), sg(K);
  for (uint64_t k = 0; k < K; ++k) sg[k] = f32_to_bf16(signs[k]);

  nThreads = std::max(1u, nThreads);
  std::vector<double> thLoss(nThreads, 0.0), thNorm(nThreads, 0.0);
  std::vector<std::thread> pool;
  pool.reserve(nThreads);

  for (uint32_t th = 0; th < nThreads; ++th) {
    uint64_t rBeg = (N * th) / nThreads;
    uint64_t rEnd = (N * (th + 1)) / nThreads;
    pool.emplace_back([&, th, rBeg, rEnd]() {
      std::vector<float> row(K);
      std::vector<int8_t> bestQ(K), curQ(K);
      std::vector<uint8_t> bestSt(K / 8), curSt(K / 8);
      const uint64_t nGroups = K / 8;
      const uint64_t nBlocks = K / 32;
      double loss = 0.0, norm = 0.0;

      auto eval_scale = [&](float s, int8_t *outQ, uint8_t *outSt, double &sumWP, double &sumPP) -> double {
        const float invS = 1.0f / s;
        double mse = 0.0;
        sumWP = 0.0;
        sumPP = 0.0;
        for (uint64_t g = 0; g < nGroups; ++g) {
          const float *wg = &row[g * 8];
          double bestErr = 1e300;
          uint8_t bst = 0;
          int8_t bq[8] = {};
          double bWP = 0.0, bPP = 0.0;
          for (uint8_t st = 0; st < 4; ++st) {
            const int a = st & 1;
            const int sh = st >> 1;
            const float invStep = sh ? 0.25f : 0.5f;
            const float off = float(a << sh);
            double err = 0.0, gWP = 0.0, gPP = 0.0;
            int8_t tq[8];
            for (int j = 0; j < 8; ++j) {
              float x = wg[j] * invS;
              int q = int(std::lrintf((x - off) * invStep));
              q = std::clamp(q, -32, 31);
              int P = (2 * q + a) << sh;
              float d = wg[j] - s * float(P);
              err += double(d) * double(d);
              gWP += double(wg[j]) * double(P);
              gPP += double(P) * double(P);
              tq[j] = int8_t(q);
            }
            if (err < bestErr) {
              bestErr = err;
              bst = st;
              bWP = gWP;
              bPP = gPP;
              std::memcpy(bq, tq, 8);
            }
          }
          mse += bestErr;
          sumWP += bWP;
          sumPP += bPP;
          outSt[g] = bst;
          std::memcpy(&outQ[g * 8], bq, 8);
        }
        return mse;
      };

      static const float kAlphas[] = {0.56f, 0.64f, 0.72f, 0.80f, 0.88f, 0.96f, 1.04f};
      for (uint64_t r = rBeg; r < rEnd; ++r) {
        dequant_row(info.type, src + r * rb, K, row.data());
        for (uint64_t k = 0; k < K; ++k) row[k] *= signs[k];
        fwht_blocks(row.data(), K, hadamardBlock);

        float amax = 0.0f;
        double rNorm = 0.0;
        for (uint64_t k = 0; k < K; ++k) {
          float v = row[k];
          amax = std::max(amax, std::fabs(v));
          rNorm += double(v) * double(v);
        }
        norm += rNorm;

        uint8_t *dst = &codes[r * rowBytesSq6];
        if (amax == 0.0f) {
          std::memset(dst, 0, rowBytesSq6);
          so[r] = f32_to_bf16(1e-30f);
          continue;
        }

        const float baseS = amax / 126.0f;
        double bestMse = 1e300, bestWP = 0.0, bestPP = 0.0;
        float bestS = baseS;
        for (float alpha : kAlphas) {
          float s = std::max(baseS * alpha, 1e-30f);
          double wp = 0.0, pp = 0.0;
          double mse = eval_scale(s, curQ.data(), curSt.data(), wp, pp);
          if (mse < bestMse) {
            bestMse = mse;
            bestS = s;
            bestWP = wp;
            bestPP = pp;
          }
        }
        // Two alternating least-squares refinements
        for (int iter = 0; iter < 2; ++iter) {
          if (bestPP <= 0.0) break;
          float sNew = float(bestWP / bestPP);
          if (!(sNew > 0.0f)) break;
          double wp = 0.0, pp = 0.0;
          double mse = eval_scale(sNew, curQ.data(), curSt.data(), wp, pp);
          if (mse < bestMse) {
            bestMse = mse;
            bestS = sNew;
            bestWP = wp;
            bestPP = pp;
          } else {
            break;
          }
        }
        // Final quantization with exact stored BF16 scale
        uint16_t sBf = f32_to_bf16(std::max(bestS, 1e-30f));
        float sExact = bf16_to_f32(sBf);
        double wp = 0.0, pp = 0.0;
        double finalMse = eval_scale(sExact, bestQ.data(), bestSt.data(), wp, pp);
        so[r] = sBf;
        loss += finalMse;

        for (uint64_t b = 0; b < nBlocks; ++b) {
          uint8_t *blk = dst + b * 25;
          for (uint64_t quad = 0; quad < 8; ++quad) {
            uint64_t idx = b * 32 + quad * 4;
            uint32_t u0 = uint32_t(bestQ[idx + 0]) & 63u;
            uint32_t u1 = uint32_t(bestQ[idx + 1]) & 63u;
            uint32_t u2 = uint32_t(bestQ[idx + 2]) & 63u;
            uint32_t u3 = uint32_t(bestQ[idx + 3]) & 63u;
            uint32_t v = u0 | (u1 << 6) | (u2 << 12) | (u3 << 18);
            blk[quad * 3 + 0] = uint8_t(v & 0xFFu);
            blk[quad * 3 + 1] = uint8_t((v >> 8) & 0xFFu);
            blk[quad * 3 + 2] = uint8_t((v >> 16) & 0xFFu);
          }
          uint64_t g0 = b * 4;
          blk[24] = uint8_t(bestSt[g0 + 0] | (bestSt[g0 + 1] << 2) |
                            (bestSt[g0 + 2] << 4) | (bestSt[g0 + 3] << 6));
        }
      }
      thLoss[th] = loss;
      thNorm[th] = norm;
    });
  }
  for (auto &t : pool) t.join();

  double lossAll = 0.0, normAll = 0.0;
  for (uint32_t th = 0; th < nThreads; ++th) {
    lossAll += thLoss[th];
    normAll += thNorm[th];
  }

  write_file(outDir / (outName + ".sq6"), codes.data(), codes.size());
  write_file(outDir / (outName + ".so"), so.data(), so.size() * 2);
  write_file(outDir / (outName + ".si"), si.data(), si.size() * 2);
  write_file(outDir / (outName + ".signs"), sg.data(), sg.size() * 2);

  double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  double rel = std::sqrt(lossAll / std::max(normAll, 1e-30));
  manifest[outName] = {
      {"shape", {N, K}},
      {"codec", "sq6-g8-a1s1-v1"},
      {"hadamard_block", hadamardBlock},
      {"rel_error", rel},
      {"src", srcName},
      {"seconds", sec},
  };
  std::printf("%-42s %6llu x %4llu  [SQ6 H%u] rel err %.4f  %.2f s\n", outName.c_str(),
              (unsigned long long)N, (unsigned long long)K, hadamardBlock, rel, sec);
  std::fflush(stdout);
}

void encode_i8_tensor(const MultiGgufReader &gguf, const std::string &srcName,
                      const std::string &outName, const fs::path &outDir, json &manifest) {
  if (manifest.contains(outName)) return;
  const auto &info = gguf.info(srcName);
  const uint64_t K = info.ne[0], N = info.ne[1];
  const uint8_t *src = gguf.ptr(info);
  const std::size_t rb = row_byte_size(info.type, K);
  encode_i8_rows(
      N, K, [&](uint64_t r, float *dst) { dequant_row(info.type, src + r * rb, K, dst); },
      outName, srcName, outDir, manifest);
}

void encode_i8_concat(const MultiGgufReader &gguf, const std::string &srcA, const std::string &srcB,
                      const std::string &outName, const fs::path &outDir, json &manifest) {
  if (manifest.contains(outName)) return;
  const auto &ia = gguf.info(srcA);
  const auto &ib = gguf.info(srcB);
  if (ia.ne[0] != ib.ne[0]) throw std::runtime_error("concat K mismatch: " + srcA + " vs " + srcB);
  const uint64_t K = ia.ne[0], Na = ia.ne[1], Nb = ib.ne[1];
  const uint8_t *pa = gguf.ptr(ia), *pb = gguf.ptr(ib);
  const std::size_t rba = row_byte_size(ia.type, K), rbb = row_byte_size(ib.type, K);
  encode_i8_rows(
      Na + Nb, K,
      [&](uint64_t r, float *dst) {
        if (r < Na) dequant_row(ia.type, pa + r * rba, K, dst);
        else dequant_row(ib.type, pb + (r - Na) * rbb, K, dst);
      },
      outName, srcA + "+" + srcB, outDir, manifest);
}

// Write a small dense BF16 tensor (shape [N, K] or [K] if N==1 and is1D) to parts.
void write_bf16_part(const std::vector<uint16_t> &vals, const std::vector<uint64_t> &shape,
                     const std::string &outName, const std::string &srcDesc,
                     const fs::path &outDir, json &manifest) {
  if (manifest.contains(outName)) return;
  write_file(outDir / (outName + ".bf16"), vals.data(), vals.size() * 2);
  manifest[outName] = {
      {"shape", shape},
      {"codec", "bf16"},
      {"src", srcDesc},
  };
}

void write_f32_part(const std::vector<float> &vals, const std::vector<uint64_t> &shape,
                    const std::string &outName, const std::string &srcDesc,
                    const fs::path &outDir, json &manifest) {
  if (manifest.contains(outName)) return;
  write_file(outDir / (outName + ".f32"), vals.data(), vals.size() * 4);
  manifest[outName] = {
      {"shape", shape},
      {"codec", "fp32"},
      {"src", srcDesc},
  };
}

// Fit SHI4-G8 (planar) on E experts, each of shape [N, K] BF16 provided in `bf16`.
void fit_shi4_stack(fit::VkFitter &fitter, const std::vector<uint16_t> &bf16,
                    uint32_t E, uint32_t N, uint32_t K, uint32_t hadamardBlock,
                    const std::string &outName, const std::string &srcDesc,
                    const fs::path &outDir, json &manifest) {
  if (manifest.contains(outName)) return;
  auto t0 = std::chrono::steady_clock::now();
  const uint64_t totalRows = uint64_t(E) * N;
  auto signs = signs_for(K, 1);
  auto res = fitter.fit(bf16.data(), E, N, K, signs, 4, hadamardBlock);

  std::vector<uint8_t> codes(totalRows * K / 2), corr(totalRows * K / 16, 0);
  std::vector<uint16_t> so(totalRows), si(uint64_t(E) * K), sg(K);
  for (uint32_t k = 0; k < K; ++k) sg[k] = f32_to_bf16(signs[k]);

  json segs = json::array(), errs = json::array();
  double lossAll = 0.0, normAll = 0.0;
  for (uint32_t e = 0; e < E; ++e) {
    uint64_t base = uint64_t(e) * N;
    for (uint32_t n = 0; n < N; ++n) {
      uint64_t r = base + n;
      for (uint32_t g = 0; g < K / 8; ++g) {
        uint32_t qw = res.q[r * (K / 8) + g];
        std::memcpy(&codes[r * K / 2 + g * 4], &qw, 4);
        uint8_t nib = uint8_t(res.r[r * (K / 8) + g]) & 15u;
        corr[r * K / 16 + g / 2] |= uint8_t(nib << (4 * (g % 2)));
      }
      so[r] = f32_to_bf16(res.co[r]);
    }
    for (uint32_t k = 0; k < K; ++k) si[uint64_t(e) * K + k] = f32_to_bf16(res.ci[uint64_t(e) * K + k]);
    segs.push_back({{"begin", base}, {"end", base + N}, {"scale_index", e}, {"part", "expert" + std::to_string(e)}});
    errs.push_back(std::sqrt(res.loss[e] / std::max(res.norm[e], 1e-30)));
    lossAll += res.loss[e];
    normAll += res.norm[e];
  }

  write_file(outDir / (outName + ".codes"), codes.data(), codes.size());
  write_file(outDir / (outName + ".corr"), corr.data(), corr.size());
  write_file(outDir / (outName + ".so"), so.data(), so.size() * 2);
  write_file(outDir / (outName + ".si"), si.data(), si.size() * 2);
  write_file(outDir / (outName + ".signs"), sg.data(), sg.size() * 2);

  double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  double rel = std::sqrt(lossAll / std::max(normAll, 1e-30));
  manifest[outName] = {
      {"shape", {totalRows, K}},
      {"segments", segs},
      {"rel_error", rel},
      {"part_errors", errs},
      {"codec", "shi4-g8-planar-v1"},
      {"hadamard_block", hadamardBlock},
      {"src", srcDesc},
      {"seconds", sec},
  };
  std::printf("%-42s %6llu x %4u  [SHI4 H%u] rel err %.4f  %.2f s\n", outName.c_str(),
              (unsigned long long)totalRows, K, hadamardBlock, rel, sec);
  std::fflush(stdout);
}

} // namespace

int main(int argc, char **argv) try {
  std::vector<fs::path> ggufPaths;
  fs::path outDir = "models/qwen4/shi4-parts", spvDir = "build/spv";
  uint32_t hadamardBlock = 512;
  uint32_t nThreads = std::min(8u, std::max(1u, std::thread::hardware_concurrency()));
  int l0 = 0, l1 = -1;
  bool onlyExperts = false;
  bool onlyHead = false;
  bool onlyMtp = false;
  bool sq6Head = false;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--gguf") ggufPaths.push_back(argv[++i]);
    else if (a == "--out") outDir = argv[++i];
    else if (a == "--spv") spvDir = argv[++i];
    else if (a == "--hadamard") hadamardBlock = uint32_t(std::stoul(argv[++i]));
    else if (a == "--threads") nThreads = uint32_t(std::stoul(argv[++i]));
    else if (a == "--only-experts") onlyExperts = true;
    else if (a == "--only-head") onlyHead = true;
    else if (a == "--only-mtp") onlyMtp = true;
    else if (a == "--sq6-head") sq6Head = true;
    else if (a == "--layers") {
      std::string s = argv[++i];
      auto d = s.find('-');
      l0 = std::stoi(s.substr(0, d));
      l1 = (d == std::string::npos) ? l0 : std::stoi(s.substr(d + 1));
    } else {
      throw std::runtime_error("unknown arg: " + a);
    }
  }
  if (ggufPaths.empty()) throw std::runtime_error("missing --gguf PATH");

  fs::create_directories(outDir);
  MultiGgufReader gguf(ggufPaths);
  const uint32_t totalBlocks = gguf.block_count(); // 41 (40 trunk + 1 MTP)
  const uint32_t trunkLayers = totalBlocks - gguf.nextn_layers(); // 40
  if (onlyMtp) {
    if (gguf.nextn_layers() == 0) throw std::runtime_error("--only-mtp requires nextn_predict_layers > 0");
    l0 = int(trunkLayers);
    l1 = int(totalBlocks) - 1;
  } else if (l1 < 0) {
    l1 = int(totalBlocks) - 1;
  }

  std::printf("Qwen4 converter: %u trunk layers + %u MTP layers, H=%u, E=%u, F=%u, H%u\n",
              trunkLayers, gguf.nextn_layers(), gguf.hidden(), gguf.experts(),
              gguf.expert_ff(), hadamardBlock);

  json manifest = json::object();
  if (fs::exists(outDir / "manifest.json"))
    manifest = json::parse(std::ifstream(outDir / "manifest.json"));
  auto save_manifest = [&]() { std::ofstream(outDir / "manifest.json") << manifest.dump(1); };

  if (onlyHead) {
    if (sq6Head)
      encode_sq6_tensor(gguf, "output.weight", "text.output_head", hadamardBlock, nThreads, outDir, manifest);
    else
      encode_i8_tensor(gguf, "output.weight", "text.output_head", outDir, manifest);
    save_manifest();
    return 0;
  }

  vk::Gpu gpu(false);
  fit::VkFitter fitter(gpu, spvDir);

  const uint32_t H = gguf.hidden();
  const uint32_t nh = gguf.heads(), nkv = gguf.kv_heads(), hd = gguf.head_dim();

  if (!onlyExperts && !onlyMtp) {
    encode_i8_tensor(gguf, "token_embd.weight", "text.token_embedding", outDir, manifest);
    save_manifest();
    if (sq6Head)
      encode_sq6_tensor(gguf, "output.weight", "text.output_head", hadamardBlock, nThreads, outDir, manifest);
    else
      encode_i8_tensor(gguf, "output.weight", "text.output_head", outDir, manifest);
    save_manifest();
    encode_i8_tensor(gguf, "output_hc_down.weight", "text.hc_head.down", outDir, manifest);
    save_manifest();
    encode_i8_tensor(gguf, "output_hc_up.weight", "text.hc_head.up", outDir, manifest);
    save_manifest();
    write_f32_part(gguf.read_f32_all("output_hc_norm.weight"), {uint64_t(gguf.hc_count()) * H},
                   "text.hc_head.norm", "output_hc_norm.weight", outDir, manifest);
    save_manifest();
  }

  for (int L = l0; L <= l1; ++L) {
    const bool isMtp = (uint32_t(L) >= trunkLayers);
    const std::string gp = "blk." + std::to_string(L) + ".";
    const std::string tp = isMtp
        ? ("mtp.layers." + std::to_string(L - int(trunkLayers)) + ".")
        : ("text.layers." + std::to_string(L) + ".");
    const bool isFullAttn = isMtp || ((uint32_t(L) + 1) % gguf.full_attn_interval() == 0);

    // 1. Routed MoE gate+up -> SHI4P H512 (interleaved per expert: [gate(F), up(F)])
    {
      const std::string outName = tp + "moe.experts.0.gate";
      if (!manifest.contains(outName)) {
        const auto &ig = gguf.info(gp + "ffn_gate_exps.weight");
        const auto &iu = gguf.info(gp + "ffn_up_exps.weight");
        const uint32_t K = uint32_t(ig.ne[0]), F = uint32_t(ig.ne[1]), E = uint32_t(ig.ne[2]);
        const uint8_t *pg = gguf.ptr(ig), *pu = gguf.ptr(iu);
        const std::size_t rbg = row_byte_size(ig.type, K), rbu = row_byte_size(iu.type, K);
        std::vector<uint16_t> bf16(uint64_t(E) * (2 * F) * K);
        std::vector<float> row(K);
        for (uint32_t e = 0; e < E; ++e) {
          for (uint32_t f = 0; f < F; ++f) {
            uint64_t srcR = uint64_t(e) * F + f;
            dequant_row(ig.type, pg + srcR * rbg, K, row.data());
            uint16_t *dstG = &bf16[(uint64_t(e) * 2 * F + f) * K];
            for (uint32_t k = 0; k < K; ++k) dstG[k] = f32_to_bf16(row[k]);
            dequant_row(iu.type, pu + srcR * rbu, K, row.data());
            uint16_t *dstU = &bf16[(uint64_t(e) * 2 * F + F + f) * K];
            for (uint32_t k = 0; k < K; ++k) dstU[k] = f32_to_bf16(row[k]);
          }
        }
        fit_shi4_stack(fitter, bf16, E, 2 * F, K, hadamardBlock, outName,
                       gp + "ffn_gate_exps.weight+" + gp + "ffn_up_exps.weight", outDir, manifest);
        save_manifest();
      }
    }

    // 2. Routed MoE down -> SHI4P H512
    {
      const std::string outName = tp + "moe.experts.0.down";
      if (!manifest.contains(outName)) {
        const auto &id = gguf.info(gp + "ffn_down_exps.weight");
        const uint32_t K = uint32_t(id.ne[0]), N = uint32_t(id.ne[1]), E = uint32_t(id.ne[2]);
        const uint8_t *pd = gguf.ptr(id);
        const std::size_t rbd = row_byte_size(id.type, K);
        std::vector<uint16_t> bf16(uint64_t(E) * N * K);
        std::vector<float> row(K);
        for (uint64_t r = 0; r < uint64_t(E) * N; ++r) {
          dequant_row(id.type, pd + r * rbd, K, row.data());
          uint16_t *dst = &bf16[r * K];
          for (uint32_t k = 0; k < K; ++k) dst[k] = f32_to_bf16(row[k]);
        }
        fit_shi4_stack(fitter, bf16, E, N, K, hadamardBlock, outName,
                       gp + "ffn_down_exps.weight", outDir, manifest);
        save_manifest();
      }
    }

    if (onlyExperts) continue;

    // 3. Shared expert -> INT8
    encode_i8_concat(gguf, gp + "ffn_gate_shexp.weight", gp + "ffn_up_shexp.weight",
                     tp + "moe.shared.gate", outDir, manifest);
    save_manifest();
    encode_i8_tensor(gguf, gp + "ffn_down_shexp.weight", tp + "moe.shared.down", outDir, manifest);
    save_manifest();

    // 4. MoE router + shared expert gate -> BF16 [E + 1, H]
    {
      const std::string outName = tp + "moe.router";
      if (!manifest.contains(outName)) {
        auto r = gguf.read_f32_all(gp + "ffn_gate_inp.weight");
        auto sg = gguf.read_f32_all(gp + "ffn_gate_inp_shexp.weight");
        std::vector<uint16_t> out(r.size() + sg.size());
        for (size_t i = 0; i < r.size(); ++i) out[i] = f32_to_bf16(r[i]);
        for (size_t i = 0; i < sg.size(); ++i) out[r.size() + i] = f32_to_bf16(sg[i]);
        write_bf16_part(out, {gguf.experts() + 1u, H}, outName,
                        gp + "ffn_gate_inp.weight+" + gp + "ffn_gate_inp_shexp.weight", outDir, manifest);
        save_manifest();
      }
    }

    // 5. Hyper-Connections (attn + ffn) -> INT8 down_inject/up + F32 norms
    for (const char *which : {"attn", "ffn"}) {
      const std::string hp = std::string("hc_") + which;
      const std::string op = tp + hp + ".";
      if (gguf.has(gp + hp + "_down_inject.weight")) {
        encode_i8_tensor(gguf, gp + hp + "_down_inject.weight", op + "down_inject", outDir, manifest);
      } else {
        encode_i8_concat(gguf, gp + hp + "_down.weight", gp + hp + "_inject.weight",
                         op + "down_inject", outDir, manifest);
      }
      save_manifest();
      encode_i8_tensor(gguf, gp + hp + "_up.weight", op + "up", outDir, manifest);
      save_manifest();
      write_f32_part(gguf.read_f32_all(gp + hp + "_norm.weight"), {uint64_t(gguf.hc_count()) * H},
                     op + "norm", gp + hp + "_norm.weight", outDir, manifest);
      save_manifest();
    }

    // 6. PLE (layer 1)
    if (gguf.has(gp + "ple_key.weight")) {
      encode_i8_tensor(gguf, gp + "ple_key.weight", tp + "ple.key", outDir, manifest);
      save_manifest();
      encode_i8_tensor(gguf, gp + "ple_value.weight", tp + "ple.value", outDir, manifest);
      save_manifest();
      for (const char *nm : {"norm_key", "norm_query", "norm_conv"}) {
        write_f32_part(gguf.read_f32_all(gp + "ple_" + nm + ".weight"),
                       {uint64_t(gguf.hc_count()) * H}, tp + "ple." + nm,
                       gp + "ple_" + nm + ".weight", outDir, manifest);
        save_manifest();
      }
      // Transpose ple_conv1d from GGUF [4, hc_dim] (tap-fast) to [4, hc_dim] (channel-fast) F32
      if (!manifest.contains(tp + "ple.conv1d")) {
        auto raw = gguf.read_f32_all(gp + "ple_conv1d.weight");
        const uint64_t C = uint64_t(gguf.hc_count()) * H;
        std::vector<float> tr(4 * C);
        for (uint64_t c = 0; c < C; ++c)
          for (uint64_t k = 0; k < 4; ++k)
            tr[k * C + c] = raw[c * 4 + k];
        write_f32_part(tr, {4, C}, tp + "ple.conv1d", gp + "ple_conv1d.weight", outDir, manifest);
        save_manifest();
      }
    }

    // 7. Block body: GDN or Full-Attention (QSA)
    if (!isFullAttn) {
      if (gguf.has(gp + "attn_qkv_gate.weight")) {
        encode_i8_tensor(gguf, gp + "attn_qkv_gate.weight", tp + "gdn.query", outDir, manifest);
      } else {
        encode_i8_concat(gguf, gp + "attn_qkv.weight", gp + "attn_gate.weight",
                         tp + "gdn.query", outDir, manifest);
      }
      save_manifest();
      encode_i8_tensor(gguf, gp + "ssm_out.weight", tp + "gdn.output", outDir, manifest);
      save_manifest();

      // Swap ssm_beta_alpha [beta(32), alpha(32)] -> gdn.a_projection [alpha(32), beta(32)] BF16
      if (!manifest.contains(tp + "gdn.a_projection")) {
        std::vector<float> alpha, beta;
        if (gguf.has(gp + "ssm_beta_alpha.weight")) {
          auto ba = gguf.read_f32_all(gp + "ssm_beta_alpha.weight");
          const size_t half = ba.size() / 2;
          beta.assign(ba.begin(), ba.begin() + half);
          alpha.assign(ba.begin() + half, ba.end());
        } else {
          alpha = gguf.read_f32_all(gp + "ssm_alpha.weight");
          beta = gguf.read_f32_all(gp + "ssm_beta.weight");
        }
        std::vector<uint16_t> out(alpha.size() + beta.size());
        for (size_t i = 0; i < alpha.size(); ++i) out[i] = f32_to_bf16(alpha[i]);
        for (size_t i = 0; i < beta.size(); ++i) out[alpha.size() + i] = f32_to_bf16(beta[i]);
        write_bf16_part(out, {uint64_t(out.size() / H), H}, tp + "gdn.a_projection",
                        gp + "ssm_beta_alpha.weight", outDir, manifest);
        save_manifest();
      }

      // ssm_a (= -exp(A_log)) -> A_log = log(-ssm_a) F32
      if (!manifest.contains(tp + "gdn.a_log")) {
        auto sa = gguf.read_f32_all(gp + "ssm_a");
        std::vector<float> alog(sa.size());
        for (size_t i = 0; i < sa.size(); ++i) alog[i] = std::log(std::max(-sa[i], 1e-30f));
        write_f32_part(alog, {uint64_t(alog.size())}, tp + "gdn.a_log", gp + "ssm_a", outDir, manifest);
        save_manifest();
      }

      write_f32_part(gguf.read_f32_all(gp + "ssm_dt.bias"), {32}, tp + "gdn.dt_bias",
                     gp + "ssm_dt.bias", outDir, manifest);
      save_manifest();

      // Transpose ssm_conv1d from GGUF [4, C] (tap-fast) to [4, C] (channel-fast) BF16 for gdn_conv.comp
      if (!manifest.contains(tp + "gdn.convolution")) {
        auto raw = gguf.read_f32_all(gp + "ssm_conv1d.weight");
        const uint64_t C = raw.size() / 4;
        std::vector<uint16_t> tr(4 * C);
        for (uint64_t c = 0; c < C; ++c)
          for (uint64_t k = 0; k < 4; ++k)
            tr[k * C + c] = f32_to_bf16(raw[c * 4 + k]);
        write_bf16_part(tr, {4, C}, tp + "gdn.convolution", gp + "ssm_conv1d.weight", outDir, manifest);
        save_manifest();
      }

      // ssm_norm -> BF16 (plain gamma, no +1 offset)
      if (!manifest.contains(tp + "gdn.norm")) {
        auto sn = gguf.read_f32_all(gp + "ssm_norm.weight");
        std::vector<uint16_t> out(sn.size());
        for (size_t i = 0; i < sn.size(); ++i) out[i] = f32_to_bf16(sn[i]);
        write_bf16_part(out, {uint64_t(sn.size())}, tp + "gdn.norm", gp + "ssm_norm.weight", outDir, manifest);
        save_manifest();
      }
    } else {
      // Full-attention QSA: repack attn_q (interleaved [q_h, gate_h]) + attn_k + attn_v
      // into [q(nh*hd), k(nkv*hd), gate(nh*hd), v(nkv*hd)] = [9216, 2048] for attn_prep.comp!
      {
        const std::string outName = tp + "attention.query";
        if (!manifest.contains(outName)) {
          const auto &iq = gguf.info(gp + "attn_q.weight");
          const auto &ik = gguf.info(gp + "attn_k.weight");
          const auto &iv = gguf.info(gp + "attn_v.weight");
          const uint64_t K = iq.ne[0];
          const uint64_t qRows = uint64_t(nh) * hd;
          const uint64_t kvRows = uint64_t(nkv) * hd;
          const uint64_t totalRows = 2 * qRows + 2 * kvRows;
          const uint8_t *pq = gguf.ptr(iq), *pk = gguf.ptr(ik), *pv = gguf.ptr(iv);
          const std::size_t rbq = row_byte_size(iq.type, K);
          const std::size_t rbk = row_byte_size(ik.type, K);
          const std::size_t rbv = row_byte_size(iv.type, K);
          encode_i8_rows(
              totalRows, K,
              [&](uint64_t r, float *dst) {
                if (r < qRows) {
                  uint64_t h = r / hd, d = r % hd;
                  uint64_t srcR = h * (2 * hd) + d;
                  dequant_row(iq.type, pq + srcR * rbq, K, dst);
                } else if (r < qRows + kvRows) {
                  dequant_row(ik.type, pk + (r - qRows) * rbk, K, dst);
                } else if (r < 2 * qRows + kvRows) {
                  uint64_t gr = r - (qRows + kvRows);
                  uint64_t h = gr / hd, d = gr % hd;
                  uint64_t srcR = h * (2 * hd) + hd + d;
                  dequant_row(iq.type, pq + srcR * rbq, K, dst);
                } else {
                  dequant_row(iv.type, pv + (r - (2 * qRows + kvRows)) * rbv, K, dst);
                }
              },
              outName, gp + "attn_{q,k,v}.weight", outDir, manifest);
          save_manifest();
        }
      }
      encode_i8_tensor(gguf, gp + "attn_output.weight", tp + "attention.output", outDir, manifest);
      save_manifest();

      // attn_q_norm / attn_k_norm: subtract 1.0 and store as BF16 to match attn_prep.comp (+1.0)
      for (auto &[srcSuf, dstSuf] : std::vector<std::pair<std::string, std::string>>{
               {"attn_q_norm.weight", "attention.query_norm"},
               {"attn_k_norm.weight", "attention.key_norm"},
           }) {
        if (!manifest.contains(tp + dstSuf)) {
          auto v = gguf.read_f32_all(gp + srcSuf);
          std::vector<uint16_t> out(v.size());
          for (size_t i = 0; i < v.size(); ++i) out[i] = f32_to_bf16(v[i] - 1.0f);
          write_bf16_part(out, {uint64_t(v.size())}, tp + dstSuf, gp + srcSuf, outDir, manifest);
          save_manifest();
        }
      }

      // Indexer: concat q_proj [512, H] + k_proj [128, H] -> [640, H] BF16; norms F32 (folded)
      if (!manifest.contains(tp + "indexer.qk_proj")) {
        auto iq = gguf.read_f32_all(gp + "indexer.q_proj.weight");
        auto ik = gguf.read_f32_all(gp + "indexer.k_proj.weight");
        std::vector<uint16_t> out(iq.size() + ik.size());
        for (size_t i = 0; i < iq.size(); ++i) out[i] = f32_to_bf16(iq[i]);
        for (size_t i = 0; i < ik.size(); ++i) out[iq.size() + i] = f32_to_bf16(ik[i]);
        write_bf16_part(out, {uint64_t(out.size() / H), H}, tp + "indexer.qk_proj",
                        gp + "indexer.{q,k}_proj.weight", outDir, manifest);
        save_manifest();
      }
      write_f32_part(gguf.read_f32_all(gp + "indexer.q_norm.weight"), {128},
                     tp + "indexer.q_norm", gp + "indexer.q_norm.weight", outDir, manifest);
      save_manifest();
      write_f32_part(gguf.read_f32_all(gp + "indexer.k_norm.weight"), {128},
                     tp + "indexer.k_norm", gp + "indexer.k_norm.weight", outDir, manifest);
      save_manifest();
    }

    // 8. MTP extra weights (blk.40.nextn.*)
    if (isMtp) {
      encode_i8_tensor(gguf, gp + "nextn.eh_proj.weight", "mtp.input_projection", outDir, manifest);
      save_manifest();
      write_f32_part(gguf.read_f32_all(gp + "nextn.enorm.weight"), {H},
                     "mtp.embedding_norm", gp + "nextn.enorm.weight", outDir, manifest);
      save_manifest();
      write_f32_part(gguf.read_f32_all(gp + "nextn.hnorm.weight"), {uint64_t(gguf.hc_count()) * H},
                     "mtp.hidden_norm", gp + "nextn.hnorm.weight", outDir, manifest);
      save_manifest();
      encode_i8_tensor(gguf, gp + "nextn.hc_head_down.weight", "mtp.hc_head.down", outDir, manifest);
      save_manifest();
      encode_i8_tensor(gguf, gp + "nextn.hc_head_up.weight", "mtp.hc_head.up", outDir, manifest);
      save_manifest();
      write_f32_part(gguf.read_f32_all(gp + "nextn.hc_head_norm.weight"), {uint64_t(gguf.hc_count()) * H},
                     "mtp.hc_head.norm", gp + "nextn.hc_head_norm.weight", outDir, manifest);
      save_manifest();
    }
  }
  return 0;
} catch (const std::exception &e) {
  std::fprintf(stderr, "error: %s\n", e.what());
  return 1;
}
