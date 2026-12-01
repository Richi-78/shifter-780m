// Fit Qwen3.6-35B-A3B's projections to SHI4-G8 (shi4-g8-v1 numerics) on the
// GPU from the original BF16 safetensors.
//
//   make_shi4 --bf16 models/bf16 --out models/shi4-parts [--layers 0-39] [--hsaco build/hip/fit.hsaco]
//
// Every weight keeps the row layout of the SQ4 checkpoint's model map, so its
// logical parameter slices stay valid; each logical part is its own fit unit
// (own input scales, one input-scale segment). Output per weight W:
//   W.codes   uint8 [N][K/2]   base codes, element k at bits 4*(k%2)
//   W.corr    uint8 [N][K/16]  group corrections, group g at bits 4*(g%2)
//   W.so      bf16  [N]        output scales
//   W.si      bf16  [S][K]     input scales, one row per segment
//   W.signs   bf16  [K]        H512 signs
// and manifest.json listing shapes, segments and fit errors.
#include "../src/hsa_rt.hpp"
#include "../src/shi4_fit.hpp"
#include "../src/vk_fit.hpp"

#include <nlohmann/json.hpp>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using json = nlohmann::json;

struct Tensor {
  const uint16_t *data;
  std::vector<uint64_t> shape;
};

// Tensors are read with pread into owned buffers, not mmapped: page-cache
// reclaim of pages mapped into an HSA process (e.g. while a download churns
// the cache) triggered KFD queue evictions that ended in GPU resets.
class Safetensors {
public:
  explicit Safetensors(const fs::path &dir) : dir_(dir) {
    json idx = json::parse(std::ifstream(dir / "model.safetensors.index.json"));
    for (auto &[k, v] : idx["weight_map"].items()) file_[k] = v.get<std::string>();
  }
  ~Safetensors() {
    for (auto &[n, fd] : fds_) ::close(fd);
  }
  Tensor get(const std::string &name) {
    auto it = file_.find(name);
    if (it == file_.end()) throw std::runtime_error("no tensor " + name);
    auto &h = header(it->second);
    auto &e = h.at(name);
    if (e["dtype"] != "BF16") throw std::runtime_error(name + " is not BF16");
    uint64_t begin = e["data_offsets"][0], end = e["data_offsets"][1];
    auto &buf = owned_[name];
    buf.resize((end - begin) / 2);
    uint64_t off = base_[it->second] + begin, done = 0, n = end - begin;
    while (done < n) {
      ssize_t r = ::pread(fds_[it->second], reinterpret_cast<char *>(buf.data()) + done, n - done, off_t(off + done));
      if (r <= 0) throw std::runtime_error("read failed: " + name);
      done += uint64_t(r);
    }
    Tensor t;
    t.data = buf.data();
    for (auto &d : e["shape"]) t.shape.push_back(d.get<uint64_t>());
    return t;
  }
  void release() { owned_.clear(); }

private:
  json &header(const std::string &file) {
    auto it = headers_.find(file);
    if (it != headers_.end()) return it->second;
    fs::path p = dir_ / file;
    int fd = ::open(p.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("cannot open " + p.string());
    fds_[file] = fd;
    uint64_t n = 0;
    if (::pread(fd, &n, 8, 0) != 8) throw std::runtime_error("short header " + p.string());
    std::string h(n, '\0');
    if (::pread(fd, h.data(), n, 8) != ssize_t(n)) throw std::runtime_error("short header " + p.string());
    base_[file] = 8 + n;
    headers_[file] = json::parse(h);
    return headers_[file];
  }
  fs::path dir_;
  std::map<std::string, std::string> file_;
  std::map<std::string, json> headers_;
  std::map<std::string, int> fds_;
  std::map<std::string, uint64_t> base_;
  std::map<std::string, std::vector<uint16_t>> owned_;
};

static uint16_t to_bf16(float f) { // values are already BF16-exact
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return uint16_t(u >> 16);
}

static void write(const fs::path &p, const void *d, size_t n) {
  std::ofstream o(p, std::ios::binary);
  o.write(static_cast<const char *>(d), std::streamsize(n));
  if (!o) throw std::runtime_error("write failed: " + p.string());
}

// One output weight assembled from several fit units (logical parts).
struct Part {
  std::vector<const uint16_t *> rows; // N source rows, each K BF16 values
};

struct Out {
  std::string name;
  uint32_t K = 0;
  std::vector<std::vector<const uint16_t *>> parts; // per segment: row pointers
  std::vector<std::string> partNames;
  uint32_t experts = 0; // >0: all parts have equal shape and fit in one batch
};

int main(int argc, char **argv) try {
  fs::path bf16 = "models/bf16", out = "models/shi4-parts", hsaco = "build/hip/fit.hsaco", spv = "build/spv";
  bool useHsa = false;
  std::string testIn, testSigns;
  uint32_t testN = 0, testK = 0;
  int l0 = 0, l1 = 39;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--bf16") bf16 = argv[++i];
    else if (a == "--out") out = argv[++i];
    else if (a == "--hsaco") hsaco = argv[++i];
    else if (a == "--hsa") useHsa = true;
    else if (a == "--test") { testIn = argv[++i]; testN = uint32_t(std::stoul(argv[++i])); testK = uint32_t(std::stoul(argv[++i])); testSigns = argv[++i]; out = argv[++i]; }
    else if (a == "--spv") spv = argv[++i];
    else if (a == "--layers") {
      std::string s = argv[++i];
      auto d = s.find('-');
      l0 = std::stoi(s.substr(0, d));
      l1 = d == std::string::npos ? l0 : std::stoi(s.substr(d + 1));
    } else throw std::runtime_error("unknown argument " + a);
  }
  if (!testIn.empty()) {
    // --test W.bf16 N K SIGNS.f32 OUT: fit one BF16 matrix, write raw results.
    vk::Gpu g(false);
    fit::VkFitter f(g, spv);
    std::ifstream in(testIn, std::ios::binary);
    std::vector<uint16_t> w(size_t(testN) * testK);
    in.read(reinterpret_cast<char *>(w.data()), std::streamsize(w.size() * 2));
    std::vector<float> sgn(testK);
    std::ifstream(testSigns, std::ios::binary).read(reinterpret_cast<char *>(sgn.data()), testK * 4);
    auto r = f.fit(w.data(), 1, testN, testK, sgn);
    std::printf("vulkan fit relative error %.4f%%\n", 100 * std::sqrt(r.loss[0] / r.norm[0]));
    write(out.string() + ".q", r.q.data(), r.q.size() * 4);
    write(out.string() + ".r", r.r.data(), r.r.size());
    write(out.string() + ".co", r.co.data(), r.co.size() * 4);
    write(out.string() + ".ci", r.ci.data(), r.ci.size() * 4);
    return 0;
  }
  fs::create_directories(out);
  json cfg = json::parse(std::ifstream(bf16 / "config.json"))["text_config"];
  // Vulkan fitter by default (stable); --hsa selects the HSA port.
  std::unique_ptr<hrt::Runtime> rt;
  std::unique_ptr<fit::Fitter> hfit;
  std::unique_ptr<vk::Gpu> gpu;
  std::unique_ptr<fit::VkFitter> vfit;
  if (useHsa) {
    rt = std::make_unique<hrt::Runtime>();
    rt->load(hsaco);
    hfit = std::make_unique<fit::Fitter>(*rt);
  } else {
    gpu = std::make_unique<vk::Gpu>(false);
    vfit = std::make_unique<fit::VkFitter>(*gpu, spv);
  }
  Safetensors st(bf16);
  json manifest = json::object();
  if (fs::exists(out / "manifest.json")) manifest = json::parse(std::ifstream(out / "manifest.json"));

  const std::string P = "model.language_model.layers.";
  for (int L = l0; L <= l1; ++L) {
    const std::string hp = P + std::to_string(L) + ".", tp = "text.layers." + std::to_string(L) + ".";
    bool full = cfg["layer_types"][L] == "full_attention";
    std::vector<Out> outs;
    auto rowsOf = [](const Tensor &t, uint64_t r0, uint64_t r1, uint64_t stride = 1, uint64_t base = 0) {
      std::vector<const uint16_t *> v;
      uint64_t K = t.shape.back();
      for (uint64_t r = r0; r < r1; ++r) v.push_back(t.data + (base + r * stride) * K);
      return v;
    };
    { // routed experts
      Tensor gu = st.get(hp + "mlp.experts.gate_up_proj"), dn = st.get(hp + "mlp.experts.down_proj");
      Out g{tp + "moe.experts.0.gate", uint32_t(gu.shape[2]), {}, {}, uint32_t(gu.shape[0])};
      Out d{tp + "moe.experts.0.down", uint32_t(dn.shape[2]), {}, {}, uint32_t(dn.shape[0])};
      for (uint64_t e = 0; e < gu.shape[0]; ++e) {
        g.parts.push_back(rowsOf(gu, e * gu.shape[1], (e + 1) * gu.shape[1]));
        d.parts.push_back(rowsOf(dn, e * dn.shape[1], (e + 1) * dn.shape[1]));
        g.partNames.push_back("expert" + std::to_string(e));
        d.partNames.push_back("expert" + std::to_string(e));
      }
      outs.push_back(std::move(g));
      outs.push_back(std::move(d));
    }
    { // shared expert
      Tensor g = st.get(hp + "mlp.shared_expert.gate_proj.weight"), u = st.get(hp + "mlp.shared_expert.up_proj.weight");
      Tensor d = st.get(hp + "mlp.shared_expert.down_proj.weight");
      outs.push_back({tp + "moe.shared.gate", uint32_t(g.shape[1]), {rowsOf(g, 0, g.shape[0]), rowsOf(u, 0, u.shape[0])}, {"gate", "up"}, 2});
      outs.push_back({tp + "moe.shared.down", uint32_t(d.shape[1]), {rowsOf(d, 0, d.shape[0])}, {"down"}, 0});
    }
    if (!full) {
      Tensor qkv = st.get(hp + "linear_attn.in_proj_qkv.weight"), z = st.get(hp + "linear_attn.in_proj_z.weight");
      Tensor o = st.get(hp + "linear_attn.out_proj.weight");
      uint64_t kq = uint64_t(cfg["linear_num_key_heads"]) * uint64_t(cfg["linear_key_head_dim"]);
      outs.push_back({tp + "gdn.query", uint32_t(qkv.shape[1]),
                      {rowsOf(qkv, 0, kq), rowsOf(qkv, kq, 2 * kq), rowsOf(qkv, 2 * kq, qkv.shape[0]), rowsOf(z, 0, z.shape[0])},
                      {"q", "k", "v", "z"}, 0});
      outs.push_back({tp + "gdn.output", uint32_t(o.shape[1]), {rowsOf(o, 0, o.shape[0])}, {"out"}, 0});
    } else {
      Tensor q = st.get(hp + "self_attn.q_proj.weight"), k = st.get(hp + "self_attn.k_proj.weight");
      Tensor v = st.get(hp + "self_attn.v_proj.weight"), o = st.get(hp + "self_attn.o_proj.weight");
      uint64_t heads = cfg["num_attention_heads"], hd = cfg["head_dim"];
      std::vector<const uint16_t *> query, gate;
      for (uint64_t h = 0; h < heads; ++h)
        for (uint64_t r = 0; r < hd; ++r) {
          query.push_back(q.data + (h * 2 * hd + r) * q.shape[1]);
          gate.push_back(q.data + (h * 2 * hd + hd + r) * q.shape[1]);
        }
      // Shifter's row order: query, key, gate, value.
      outs.push_back({tp + "attention.query", uint32_t(q.shape[1]),
                      {query, rowsOf(k, 0, k.shape[0]), gate, rowsOf(v, 0, v.shape[0])}, {"query", "key", "gate", "value"}, 0});
      outs.push_back({tp + "attention.output", uint32_t(o.shape[1]), {rowsOf(o, 0, o.shape[0])}, {"out"}, 0});
    }

    for (auto &w : outs) {
      if (manifest.contains(w.name)) continue; // resumable
      auto t0 = std::chrono::steady_clock::now();
      const uint32_t K = w.K;
      auto signs = fit::signs_for(K, 1);
      uint64_t N = 0;
      for (auto &p : w.parts) N += p.size();
      std::vector<uint8_t> codes(N * K / 2), corr(N * K / 16);
      std::vector<uint16_t> so(N), si(w.parts.size() * K), sg(K);
      for (uint32_t k = 0; k < K; ++k) sg[k] = to_bf16(signs[k]);
      json segs = json::array(), errs = json::array();
      double lossAll = 0, normAll = 0;
      // Group consecutive parts of equal row count into one batch.
      uint64_t row0 = 0;
      for (size_t a = 0; a < w.parts.size();) {
        size_t b = a + 1;
        while (b < w.parts.size() && w.parts[b].size() == w.parts[a].size()) ++b;
        uint32_t M = uint32_t(b - a), Nn = uint32_t(w.parts[a].size());
        std::vector<uint16_t> src(uint64_t(M) * Nn * K);
        for (size_t s = a; s < b; ++s)
          for (uint32_t r = 0; r < Nn; ++r)
            std::memcpy(&src[((s - a) * Nn + r) * K], w.parts[s][r], K * 2);
        auto res = vfit ? vfit->fit(src.data(), M, Nn, K, signs) : hfit->fit(src.data(), nullptr, M, Nn, K, signs);
        for (uint32_t m = 0; m < M; ++m) {
          size_t s = a + m;
          uint64_t base = row0 + uint64_t(m) * Nn;
          for (uint32_t r = 0; r < Nn; ++r) {
            uint64_t row = uint64_t(m) * Nn + r, out_r = base + r;
            for (uint32_t g = 0; g < K / 8; ++g) {
              uint32_t qw = res.q[row * (K / 8) + g];
              std::memcpy(&codes[out_r * K / 2 + g * 4], &qw, 4);
              uint8_t nib = uint8_t(res.r[row * (K / 8) + g]) & 15;
              corr[out_r * K / 16 + g / 2] |= uint8_t(nib << (4 * (g % 2)));
            }
            so[out_r] = to_bf16(res.co[row]);
          }
          for (uint32_t k = 0; k < K; ++k) si[s * K + k] = to_bf16(res.ci[uint64_t(m) * K + k]);
          segs.push_back({{"begin", base}, {"end", base + Nn}, {"scale_index", s}, {"part", w.partNames[s]}});
          errs.push_back(std::sqrt(res.loss[m] / std::max(res.norm[m], 1e-30)));
          lossAll += res.loss[m];
          normAll += res.norm[m];
        }
        row0 += uint64_t(M) * Nn;
        a = b;
      }
      write(out / (w.name + ".codes"), codes.data(), codes.size());
      write(out / (w.name + ".corr"), corr.data(), corr.size());
      write(out / (w.name + ".so"), so.data(), so.size() * 2);
      write(out / (w.name + ".si"), si.data(), si.size() * 2);
      write(out / (w.name + ".signs"), sg.data(), sg.size() * 2);
      double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      double rel = std::sqrt(lossAll / std::max(normAll, 1e-30));
      manifest[w.name] = {{"shape", {N, K}}, {"segments", segs}, {"rel_error", rel}, {"part_errors", errs},
                          {"codec", "shi4-g8-planar-v1"}, {"seconds", sec}};
      std::printf("%-36s %6llu x %4u  rel err %.4f  %.1f s\n", w.name.c_str(), (unsigned long long)N, K, rel, sec);
      std::fflush(stdout);
      std::ofstream(out / "manifest.json") << manifest.dump(1);
    }
    st.release();
  }
  return 0;
} catch (const std::exception &e) {
  std::fprintf(stderr, "error: %s\n", e.what());
  return 1;
}
