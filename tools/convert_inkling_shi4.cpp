// Fit & quantize Inkling-2-Mini (GGUF) into Shifter SHI4-G8 (H128/H256/H512)
// for routed MoE experts and INT8 per-output-channel for dense projections.
//
//   convert_inkling_shi4 --gguf SRC.gguf --out PARTS_DIR [--layers 0-23] [--hadamard 128] [--spv build/spv]
//
// Reads any GGUF containing F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K, or NVFP4
// tensors, folds per-expert `.scale` tensors into weights before fitting,
// runs VkFitter on the routed expert stacks, and writes raw part files +
// manifest.json for tools/pack_inkling_shi4.py.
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
#include <random>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

enum GgmlType : uint32_t {
  T_F32 = 0,
  T_F16 = 1,
  T_Q8_0 = 8,
  T_Q4_K = 12,
  T_Q5_K = 13,
  T_Q6_K = 14,
  T_BF16 = 30,
  T_NVFP4 = 40,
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

float ue4m3_to_f32(uint8_t x) {
  if (x == 0 || x == 0x7F) return 0.0f;
  int exp = (x >> 3) & 0xF;
  int man = x & 0x7;
  float raw = (exp == 0) ? std::ldexp(float(man), -9) : std::ldexp(1.0f + float(man) / 8.0f, exp - 7);
  return raw * 0.5f;
}

void get_scale_min_k4(int j, const uint8_t *q, uint8_t &d, uint8_t &m) {
  if (j < 4) {
    d = q[j] & 63;
    m = q[j + 4] & 63;
  } else {
    d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
    m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
  }
}

std::size_t row_byte_size(uint32_t type, uint64_t k) {
  switch (type) {
  case T_F32: return k * 4;
  case T_F16: return k * 2;
  case T_BF16: return k * 2;
  case T_Q8_0: return (k / 32) * 34;
  case T_Q4_K: return (k / 256) * 144;
  case T_Q5_K: return (k / 256) * 176;
  case T_Q6_K: return (k / 256) * 210;
  case T_NVFP4: return (k / 64) * 36;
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
  if (type == T_Q4_K) {
    const uint64_t nb = k / 256;
    for (uint64_t b = 0; b < nb; ++b) {
      const uint8_t *blk = src + b * 144;
      uint16_t dh, mh;
      std::memcpy(&dh, blk, 2);
      std::memcpy(&mh, blk + 2, 2);
      float d = f16_to_f32(dh), minv = f16_to_f32(mh);
      const uint8_t *sc = blk + 4;
      const uint8_t *q = blk + 16;
      float *y = dst + b * 256;
      int is = 0;
      for (int j = 0; j < 256; j += 64) {
        uint8_t s1, m1, s2, m2;
        get_scale_min_k4(is + 0, sc, s1, m1);
        get_scale_min_k4(is + 1, sc, s2, m2);
        float d1 = d * s1, b1 = minv * m1;
        float d2 = d * s2, b2 = minv * m2;
        for (int l = 0; l < 32; ++l) y[l] = d1 * float(q[l] & 0xF) - b1;
        for (int l = 0; l < 32; ++l) y[l + 32] = d2 * float(q[l] >> 4) - b2;
        y += 64;
        q += 32;
        is += 2;
      }
    }
    return;
  }
  if (type == T_Q5_K) {
    const uint64_t nb = k / 256;
    for (uint64_t b = 0; b < nb; ++b) {
      const uint8_t *blk = src + b * 176;
      uint16_t dh, mh;
      std::memcpy(&dh, blk, 2);
      std::memcpy(&mh, blk + 2, 2);
      float d = f16_to_f32(dh), minv = f16_to_f32(mh);
      const uint8_t *sc = blk + 4;
      const uint8_t *qh = blk + 16;
      const uint8_t *ql = blk + 48;
      float *y = dst + b * 256;
      int is = 0;
      uint8_t u1 = 1, u2 = 2;
      for (int j = 0; j < 256; j += 64) {
        uint8_t s1, m1, s2, m2;
        get_scale_min_k4(is + 0, sc, s1, m1);
        get_scale_min_k4(is + 1, sc, s2, m2);
        float d1 = d * s1, b1 = minv * m1;
        float d2 = d * s2, b2 = minv * m2;
        for (int l = 0; l < 32; ++l)
          y[l] = d1 * float((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - b1;
        for (int l = 0; l < 32; ++l)
          y[l + 32] = d2 * float((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - b2;
        y += 64;
        ql += 32;
        is += 2;
        u1 <<= 2;
        u2 <<= 2;
      }
    }
    return;
  }
  if (type == T_Q6_K) {
    const uint64_t nb = k / 256;
    for (uint64_t b = 0; b < nb; ++b) {
      const uint8_t *blk = src + b * 210;
      const uint8_t *ql = blk;
      const uint8_t *qh = blk + 128;
      const int8_t *sc = reinterpret_cast<const int8_t *>(blk + 192);
      uint16_t dh;
      std::memcpy(&dh, blk + 208, 2);
      float d = f16_to_f32(dh);
      float *y = dst + b * 256;
      for (int n = 0; n < 256; n += 128) {
        for (int l = 0; l < 32; ++l) {
          int is = l / 16;
          int q1 = int((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
          int q2 = int((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
          int q3 = int((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
          int q4 = int((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
          y[l + 0] = d * float(sc[is + 0]) * float(q1);
          y[l + 32] = d * float(sc[is + 2]) * float(q2);
          y[l + 64] = d * float(sc[is + 4]) * float(q3);
          y[l + 96] = d * float(sc[is + 6]) * float(q4);
        }
        y += 128;
        ql += 64;
        qh += 32;
        sc += 8;
      }
    }
    return;
  }
  if (type == T_NVFP4) {
    static constexpr int8_t kv[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    const uint64_t nb = k / 64;
    for (uint64_t b = 0; b < nb; ++b) {
      const uint8_t *blk = src + b * 36;
      for (int s = 0; s < 4; ++s) {
        float d = ue4m3_to_f32(blk[s]);
        float *yb = dst + b * 64 + s * 16;
        const uint8_t *qs = blk + 4 + s * 8;
        for (int j = 0; j < 8; ++j) {
          yb[j] = float(kv[qs[j] & 0x0F]) * d;
          yb[j + 8] = float(kv[qs[j] >> 4]) * d;
        }
      }
    }
    return;
  }
  throw std::runtime_error("unsupported ggml_type " + std::to_string(type));
}

struct GgufTensor {
  std::vector<uint64_t> ne;
  uint32_t type = 0;
  uint64_t offset = 0;
};

class GgufReader {
public:
  explicit GgufReader(const fs::path &path) {
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) throw std::runtime_error("cannot open " + path.string());
    struct stat st {};
    fstat(fd_, &st);
    size_ = std::size_t(st.st_size);
    void *m = ::mmap(nullptr, size_, PROT_READ, MAP_SHARED, fd_, 0);
    if (m == MAP_FAILED) throw std::runtime_error("mmap failed");
    base_ = static_cast<const uint8_t *>(m);
    parse();
  }
  ~GgufReader() {
    if (base_) ::munmap(const_cast<uint8_t *>(base_), size_);
    if (fd_ >= 0) ::close(fd_);
  }
  bool has(const std::string &name) const { return tensors_.count(name) != 0; }
  const GgufTensor &info(const std::string &name) const { return tensors_.at(name); }
  const uint8_t *ptr(const GgufTensor &t) const { return base_ + dataStart_ + t.offset; }

  std::vector<float> read_f32_vector(const std::string &name) const {
    const auto &t = info(name);
    uint64_t n = 1;
    for (auto d : t.ne) n *= d;
    std::vector<float> out(n);
    dequant_row(t.type, ptr(t), n, out.data());
    return out;
  }

  uint32_t layers() const { return layers_; }

private:
  void parse() {
    const uint8_t *p = base_, *end = base_ + size_;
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
      if (k == "inkling2_loop.block_count" && kind == 4) layers_ = get_u32();
      else skip(kind);
    }
    for (uint64_t i = 0; i < nt; ++i) {
      std::string name = get_str();
      uint32_t nd = get_u32();
      GgufTensor t;
      t.ne.resize(nd);
      for (uint32_t d = 0; d < nd; ++d) t.ne[d] = get_u64();
      t.type = get_u32();
      t.offset = get_u64();
      tensors_[name] = std::move(t);
    }
    dataStart_ = (std::size_t(p - base_) + 31) / 32 * 32;
  }

  int fd_ = -1;
  const uint8_t *base_ = nullptr;
  std::size_t size_ = 0, dataStart_ = 0;
  uint32_t layers_ = 24;
  std::map<std::string, GgufTensor> tensors_;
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

void encode_i8_tensor(const GgufReader &gguf, const std::string &srcName, const std::string &outName,
                      const fs::path &outDir, json &manifest) {
  if (manifest.contains(outName)) return;
  auto t0 = std::chrono::steady_clock::now();
  const auto &info = gguf.info(srcName);
  const uint64_t K = info.ne[0], N = info.ne[1];
  const uint8_t *src = gguf.ptr(info);
  const std::size_t rbytes = row_byte_size(info.type, K);

  std::vector<int8_t> codes(N * K);
  std::vector<uint16_t> so(N), si(K, f32_to_bf16(1.0f));
  std::vector<float> row(K);
  double lossAll = 0.0, normAll = 0.0;

  for (uint64_t n = 0; n < N; ++n) {
    dequant_row(info.type, src + n * rbytes, K, row.data());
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
      {"src", srcName},
      {"seconds", sec},
  };
  std::printf("%-42s %6llu x %4llu  [I8]   rel err %.4f  %.2f s\n", outName.c_str(), (unsigned long long)N,
              (unsigned long long)K, rel, sec);
  std::fflush(stdout);
}

void fit_shi4_experts(const GgufReader &gguf, fit::VkFitter &fitter, const std::string &srcWeight,
                      const std::string &srcScale, const std::string &outName, const fs::path &outDir,
                      uint32_t hadamardBlock, json &manifest) {
  if (manifest.contains(outName)) return;
  auto t0 = std::chrono::steady_clock::now();
  const auto &info = gguf.info(srcWeight);
  const uint32_t K = uint32_t(info.ne[0]), N = uint32_t(info.ne[1]), E = uint32_t(info.ne[2]);
  const uint64_t totalRows = uint64_t(E) * N;
  const uint8_t *src = gguf.ptr(info);
  const std::size_t rbytes = row_byte_size(info.type, K);

  std::vector<float> expScales(E, 1.0f);
  if (gguf.has(srcScale)) expScales = gguf.read_f32_vector(srcScale);

  std::vector<uint16_t> bf16(totalRows * K);
  std::vector<float> row(K);
  for (uint32_t e = 0; e < E; ++e) {
    float sc = expScales[e];
    for (uint32_t n = 0; n < N; ++n) {
      uint64_t r = uint64_t(e) * N + n;
      dequant_row(info.type, src + r * rbytes, K, row.data());
      uint16_t *dst = &bf16[r * K];
      for (uint32_t k = 0; k < K; ++k) dst[k] = f32_to_bf16(row[k] * sc);
    }
  }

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
      {"src", srcWeight},
      {"seconds", sec},
  };
  std::printf("%-42s %6llu x %4u  [SHI4 H%u] rel err %.4f  %.2f s\n", outName.c_str(),
              (unsigned long long)totalRows, K, hadamardBlock, rel, sec);
  std::fflush(stdout);
}

} // namespace

int main(int argc, char **argv) try {
  fs::path ggufPath, outDir = "models/inkling2/shi4-parts", spvDir = "build/spv";
  uint32_t hadamardBlock = 128;
  int l0 = 0, l1 = -1;
  bool onlyExperts = false;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--gguf") ggufPath = argv[++i];
    else if (a == "--out") outDir = argv[++i];
    else if (a == "--spv") spvDir = argv[++i];
    else if (a == "--hadamard") hadamardBlock = uint32_t(std::stoul(argv[++i]));
    else if (a == "--only-experts") onlyExperts = true;
    else if (a == "--layers") {
      std::string s = argv[++i];
      auto d = s.find('-');
      l0 = std::stoi(s.substr(0, d));
      l1 = (d == std::string::npos) ? l0 : std::stoi(s.substr(d + 1));
    } else {
      throw std::runtime_error("unknown arg: " + a);
    }
  }
  if (ggufPath.empty()) throw std::runtime_error("missing --gguf PATH");

  fs::create_directories(outDir);
  GgufReader gguf(ggufPath);
  if (l1 < 0) l1 = int(gguf.layers()) - 1;

  vk::Gpu gpu(false);
  fit::VkFitter fitter(gpu, spvDir);

  json manifest = json::object();
  if (fs::exists(outDir / "manifest.json")) manifest = json::parse(std::ifstream(outDir / "manifest.json"));

  auto save_manifest = [&]() { std::ofstream(outDir / "manifest.json") << manifest.dump(1); };

  if (!onlyExperts) {
    encode_i8_tensor(gguf, "token_embd.weight", "text.embed", outDir, manifest);
    save_manifest();
    encode_i8_tensor(gguf, "output.weight", "lm_head", outDir, manifest);
    save_manifest();
  }

  for (int L = l0; L <= l1; ++L) {
    const std::string gp = "blk." + std::to_string(L) + ".";
    const std::string tp = "text.layers." + std::to_string(L) + ".";

    fit_shi4_experts(gguf, fitter, gp + "ffn_gate_up_exps.weight", gp + "ffn_gate_up_exps.scale",
                     tp + "moe.experts.0.gate", outDir, hadamardBlock, manifest);
    save_manifest();
    fit_shi4_experts(gguf, fitter, gp + "ffn_down_exps.weight", gp + "ffn_down_exps.scale",
                     tp + "moe.experts.0.down", outDir, hadamardBlock, manifest);
    save_manifest();

    if (!onlyExperts) {
      for (auto &[srcSuffix, outSuffix] : std::vector<std::pair<std::string, std::string>>{
               {"attn_q.weight", "attention.q"},
               {"attn_k.weight", "attention.k"},
               {"attn_v.weight", "attention.v"},
               {"attn_gate.weight", "attention.gate"},
               {"attn_rel.weight", "attention.rel"},
               {"attn_output.weight", "attention.output"},
           }) {
        encode_i8_tensor(gguf, gp + srcSuffix, tp + outSuffix, outDir, manifest);
        save_manifest();
      }
    }
  }
  return 0;
} catch (const std::exception &e) {
  std::fprintf(stderr, "error: %s\n", e.what());
  return 1;
}
