// Mistral 5 Nano / NemoChonk. Layer-major microbatches share dense projections
// and route together. Recurrent updates and causal attention stay in order.
#include "model.hpp"
#include "expert_cache.hpp"
#include "nemo_router.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace eng {
namespace {
using Clock = std::chrono::steady_clock;
constexpr uint32_t H = 3072, D = 768, F = 4096, channels = 16896;
constexpr uint64_t ringBytes = 3 * channels * 4;
constexpr uint64_t stateBytes = ringBytes + 24 * 128 * 64 * 4;
constexpr uint32_t chunk = 128;
using nemo::maxBatch;
constexpr uint32_t tile = 4;
struct Host {
  float embedding[maxBatch][H], router[maxBatch][nemo::experts];
  uint64_t up[maxBatch * nemo::topK], down[maxBatch * nemo::topK];
  float weights[maxBatch][nemo::topK];
  uint32_t order[maxBatch * nemo::topK];
};
struct Gemv { uint64_t w, x, y, order; uint32_t k, rows, rowBytes, indirect, xStride, yStride, count; };
struct Plain { uint64_t w, x, y; uint32_t k, rows; };
struct Hc { uint64_t streams, weights, mix, x, extra; uint32_t hidden; };
struct Norm { uint64_t x, w, y, gate; uint32_t n, offset; float eps; };
struct Conv { uint64_t x, w, ring; };
struct Gdp { uint64_t qkv, alpha, beta, a, dt, state, gate, norm, y; float eps, decayMin; };
struct IndexNorm { uint64_t x, w, bias, y; uint32_t n; float eps; };
struct IndexScore { uint64_t q, kv, weights, scores; uint32_t n; };
struct TopK { uint64_t scores, indices; uint32_t pos, stride, k; };
struct Mqa { uint64_t q, kv, indices, part; uint32_t n, chunks; };
struct Merge { uint64_t part, gate, y; uint32_t chunks, n, gateStride, heads, chunkSize; };
struct Sum { uint64_t x, weights, pos, y; uint32_t n, k; };
} // namespace

void Model::nemo_init(const std::filesystem::path &spv) {
  const auto &c = config();
  if (!opt_.capacity || opt_.capacity > std::min(c.contextLength, 1048576u))
    throw sq::Error("invalid --capacity for NemoChonk context length");
  const uint64_t budget = uint64_t(opt_.expertCacheGiB ? opt_.expertCacheGiB : 8) << 30;
  expertCache_ = std::make_unique<ExpertCache>(gpu_, ck_, budget, opt_.ioBackend.empty() ? "auto" : opt_.ioBackend);
  // Even disjoint top-k sets must fit until the batch's expert dispatch retires.
  if (!opt_.trace && !std::getenv("ENGINE_SERIAL_PREFILL"))
    nemoBatch_ = std::min({maxBatch, std::max(1u, opt_.chunk), expertCache_->max_tokens()});
  nemoGroup_ = nemoBatch_ > 1 && !std::getenv("ENGINE_NEMO_UNGROUPED");
  std::fprintf(stderr, "nemochonk: prefill microbatch %u%s\n", nemoBatch_, nemoGroup_ ? ", grouped experts" : "");
  auto mk = [&](const char *name, uint32_t bytes, std::vector<uint32_t> spec = {}) {
    return gpu_.pipeline(spv / (std::string(name) + ".spv"), bytes, std::move(spec));
  };
  pipe_["bf16"] = mk("gemv_bf16", sizeof(Plain));
  pipe_["f32"] = mk("gemv_bf16", sizeof(Plain), {1});
  pipe_["hc"] = mk("nemo_hc", sizeof(Hc));
  pipe_["norm"] = mk("rmsnorm", sizeof(Norm), {1});
  pipe_["conv"] = mk("nemo_conv", sizeof(Conv));
  pipe_["gdp"] = mk("nemo_gdp", sizeof(Gdp));
  pipe_["index_norm"] = mk("nemo_index_norm", sizeof(IndexNorm));
  pipe_["index_score"] = mk("nemo_index_score", sizeof(IndexScore));
  pipe_["topk"] = mk("qwen4_qsa_topk", sizeof(TopK), {1});
  pipe_["mqa"] = mk("nemo_mqa", sizeof(Mqa));
  pipe_["merge"] = mk("attn_merge", sizeof(Merge));
  pipe_["relu2"] = mk("nemo_relu2", sizeof(uint64_t));
  pipe_["sum"] = mk("inkling_moe_sum", sizeof(Sum));

  // Pack only resident weights. Build per-type pipelines even for types
  // appearing exclusively in the streamed stacks (mixed GSQ-RCO allocation).
  std::vector<uint64_t> sizes;
  for (const auto &[name, w] : ck_.weights()) {
    if (name == "token_embd.weight" || name.ends_with("exp_probs_b.bias")) continue;
    if (w.codec == sq::Codec::GGML) {
      std::string key = std::to_string(w.ggmlType);
      if (!pipe_.count(key)) pipe_[key] = mk("gemv_ggml_f32", sizeof(Gemv), {w.ggmlType});
      if (nemoGroup_ && w.expertCount && !pipe_.count("pair" + key))
        pipe_["pair" + key] = mk("gemv_ggml_f32", sizeof(Gemv), {w.ggmlType, 2});
      if (nemoBatch_ >= tile && (!w.expertCount || nemoGroup_) && name != "output.weight" && !pipe_.count("tile" + key))
        pipe_["tile" + key] = mk("gemv_ggml_f32", sizeof(Gemv), {w.ggmlType, tile});
    }
    if (w.expertCount) continue;
    uint64_t bytes = ck_.tensor_size(name);
    if (sizes.empty() || sizes.back() + bytes > (512ull << 20)) sizes.push_back(0);
    weights_[name] = {uint32_t(sizes.size() - 1), sizes.back(), bytes};
    sizes.back() += (bytes + 255) & ~uint64_t(255);
  }
  for (auto bytes : sizes) arenas_.push_back(gpu_.alloc(bytes, "NemoChonk weights"));
  for (const auto &[name, at] : weights_) {
    int fd;
    size_t off;
    if (!ck_.shard_locate(ck_.tensor(name).data, fd, off)) throw sq::Error("unmapped GGUF weight " + name);
    gpu_.upload_stage_fd(fd, off, arenas_[at.arena], at.off, at.size);
  }
  gpu_.upload_flush();

  uint64_t bytes = 0;
  auto region = [&](const char *name, uint32_t n, bool shared = false) {
    off_[name] = bytes;
    bytes += (n * (shared ? 1 : nemoBatch_) * 4u + 255u) & ~255u;
  };
  region("streams", H * 3);
  region("x", H);
  region("shortcut", H);
  region("update", H);
  region("shared", H);
  region("qkv", channels);
  region("gate", 1536);
  region("alpha", 24);
  region("beta", 72);
  region("mixed", 4096);
  region("idx", H);
  region("idx_q", 512);
  region("idx_w", 4);
  region("scores", opt_.capacity, true);
  region("indices", c.indexerBudget, true);
  region("part", c.heads * ((c.indexerBudget + chunk - 1) / chunk) * 258, true);
  region("latent", D);
  region("ff", nemo::topK * F); // also holds the 12288-wide dense FFN
  region("down", nemo::topK * D);
  scratch_ = gpu_.alloc(bytes, "NemoChonk scratch");
  gdnLayers_ = c.layers - kv_slice_count();
  state_ = gpu_.alloc(stateBytes * gdnLayers_, "GDP state and conv rings");
  kvElemBytes_ = (2 * c.headDim + c.indexerHeadDim) * 4;
  const uint64_t stride = uint64_t(opt_.capacity) * kvElemBytes_;
  const uint64_t kvBytes = kv_slice_count() * stride;
  if (gpu_.info().sparseBuffer && !std::getenv("ENGINE_EAGER_KV")) {
    kv_ = gpu_.alloc_sparse(kvBytes, "MQA and indexer KV");
    if (!kv_.sparseAlign || stride % kv_.sparseAlign || (kvSlabTokens_ * kvElemBytes_) % kv_.sparseAlign)
      gpu_.free(kv_);
  }
  if (!kv_.buffer) {
    kv_ = gpu_.alloc(kvBytes, "MQA and indexer KV");
    kvCommitted_ = opt_.capacity;
  }
  ioLogitsOff_ = (std::max<size_t>(sizeof(Host), 3 * H * 4) + 255) & ~uint64_t(255);
  io_ = gpu_.alloc_host(ioLogitsOff_ + c.vocab * 4 + (opt_.trace ? c.layers * 3 * H * 4 : 0), "NemoChonk I/O");
  reset();
}

void Model::nemo_mat(const std::string &name, uint64_t x, uint64_t y, uint32_t tokens, uint32_t yStride) {
  const auto &w = ck_.weight(name);
  const uint32_t n = uint32_t(w.n), k = uint32_t(w.k);
  if (w.expertCount) throw sq::Error("bad NemoChonk dispatch for " + name);
  if (!yStride) yStride = n;
  if (w.codec == sq::Codec::GGML) {
    const bool tiled = tokens >= tile;
    Gemv p{addr(name), x, y, 0, k, n, w.ggmlRowBytes, 0, k, yStride, tokens};
    auto key = (tiled ? "tile" : "") + std::to_string(w.ggmlType);
    gpu_.dispatch(pipe_.at(key), p, (n + 7) / 8, tiled ? (tokens + tile - 1) / tile : p.count);
  } else {
    // Split a possible unquantized 256K output head at the Vulkan grid limit.
    for (uint32_t r = 0; r < n; r += 131072) {
      Plain p{addr(name) + uint64_t(r) * w.ggmlRowBytes, x, y + r * 4, k, std::min(131072u, n-r)};
      auto &pipeline = pipe_.at(w.codec == sq::Codec::F32 ? "f32" : "bf16");
      uint32_t batch = yStride == p.rows ? tokens : 1;
      for (uint32_t t = 0; t < tokens; t += batch) {
        gpu_.dispatch(pipeline, p, (p.rows + 3) / 4, batch);
        p.x += k * 4;
        p.y += yStride * 4;
      }
    }
  }
}

void Model::nemo_mixer(const std::string &p, bool attention, uint32_t index, uint32_t tokens) {
  const auto &c = config();
  auto R = [&](const char *s) { return scratch_.address + off_.at(s); };
  const uint64_t x = R("x"), q = R("qkv"), out = R("mixed");
  nemo_mat(p + "attn_q.weight", x, q, tokens, attention ? 4096 : channels);
  if (!attention) {
    const uint64_t ring = state_.address + stateBytes * index;
    nemo_mat(p + "attn_k.weight", x, q + 3072 * 4, tokens, channels);
    nemo_mat(p + "attn_v.weight", x, q + 12288 * 4, tokens, channels);
    nemo_mat(p + "attn_gate.weight", x, R("gate"), tokens);
    nemo_mat(p + "ssm_alpha.weight", x, R("alpha"), tokens);
    nemo_mat(p + "ssm_beta.weight", x, R("beta"), tokens);
    gpu_.barrier();
    for (uint32_t t = 0; t < tokens; ++t) {
      gpu_.dispatch(pipe_.at("conv"), Conv{q + t * channels * 4, addr(p + "ssm_conv1d.weight"), ring}, channels / 128);
      gpu_.barrier();
    }
    for (uint32_t t = 0; t < tokens; ++t) {
      if (t) gpu_.barrier();
      Gdp g{q + t * channels * 4, R("alpha") + t * 24 * 4, R("beta") + t * 72 * 4,
            addr(p + "ssm_a.weight"), addr(p + "ssm_dt.bias"), ring + ringBytes,
            R("gate") + t * 1536 * 4, addr(p + "ssm_norm.weight"), out + t * 1536 * 4, c.eps, c.decayMin};
      gpu_.dispatch(pipe_.at("gdp"), g, c.linKeyHeads);
    }
  } else {
    const uint64_t kv = kv_.address + uint64_t(index) * opt_.capacity * kvElemBytes_;
    const uint64_t row = kv + uint64_t(pos_) * kvElemBytes_;
    nemo_mat(p + "attn_k.weight", x, row, tokens, kvElemBytes_ / 4);
    nemo_mat(p + "attn_v.weight", x, row + 256 * 4, tokens, kvElemBytes_ / 4);
    nemo_mat(p + "indexer.attn_k.weight", x, R("idx"), tokens);
    gpu_.barrier();
    auto indexNorm = [&](const std::string &which, uint64_t in, uint64_t dest, uint32_t n) {
      auto key = p + "indexer." + which + "_norm.";
      gpu_.dispatch(pipe_.at("index_norm"), IndexNorm{in, addr(key + "weight"), addr(key + "bias"), dest, n, c.indexerEps}, 1);
    };
    for (uint32_t t = 0; t < tokens; ++t)
      indexNorm("k", R("idx") + t * 128 * 4, row + t * kvElemBytes_ + 512 * 4, 128);
    // Keys for later tokens are already present but never in the query's visible prefix.
    for (uint32_t t = 0; t < tokens; ++t) {
      gpu_.barrier();
      const uint32_t pos = pos_ + t;
      const uint32_t n = std::min(pos + 1, c.indexerBudget), chunks = (n + chunk - 1) / chunk;
      uint64_t indices = 0;
      if (pos + 1 > c.indexerBudget) {
        indices = R("indices");
        indexNorm("q", x + t * H * 4, R("idx"), H);
        nemo_mat(p + "indexer.proj.weight", x + t * H * 4, R("idx_w"));
        gpu_.barrier();
        nemo_mat(p + "indexer.attn_q_b.weight", R("idx"), R("idx_q"));
        gpu_.barrier();
        IndexScore score{R("idx_q"), kv, R("idx_w"), R("scores"), pos + 1};
        gpu_.dispatch(pipe_.at("index_score"), score, std::min(65535u, (pos + 4) / 4));
        gpu_.barrier();
        gpu_.dispatch(pipe_.at("topk"), TopK{R("scores"), indices, pos, opt_.capacity, n}, 1);
        gpu_.barrier();
      }
      gpu_.dispatch(pipe_.at("mqa"), Mqa{q + t * 4096 * 4, kv, indices, R("part"), n, chunks}, c.heads, chunks);
      gpu_.barrier();
      gpu_.dispatch(pipe_.at("merge"), Merge{R("part"), 0, out + t * 4096 * 4, chunks, n, 0, c.heads, chunk}, c.heads);
    }
  }
  gpu_.barrier();
  nemo_mat(p + "attn_output.weight", out, R("update"), tokens);
  gpu_.barrier();
}

std::vector<float> Model::nemo_forward(std::span<const uint32_t> ids, int stopAfter, bool logits) {
  const auto &c = config();
  if (ids.empty() || ids.size() > nemoBatch_) throw sq::Error("invalid NemoChonk batch");
  const uint32_t tokens = uint32_t(ids.size());
  if (pos_ + tokens > opt_.capacity) throw sq::Error("context capacity exhausted");
  if (stopAfter >= int(c.layers)) throw sq::Error("NemoChonk layer out of range");
  const auto start = Clock::now();
  const auto before = expertCache_->stats;
  double readMs = 0;
  const bool grouped = nemoGroup_ && tokens > 1;
  uint32_t expertTiles = 0;
  ensure_kv(pos_ + tokens);
  auto *host = static_cast<Host *>(io_.map);
  for (uint32_t t = 0; t < tokens; ++t) embed_token(ids[t], host->embedding[t]);
  const uint64_t traceOff = ioLogitsOff_ + c.vocab * 4;
  auto R = [&](const char *s) { return scratch_.address + off_.at(s); };
  const uint64_t streams = R("streams"), x = R("x"), ff = R("ff"), shortcut = R("shortcut");
  auto norm = [&](uint64_t in, const std::string &w, uint32_t n) {
    gpu_.dispatch(pipe_.at("norm"), Norm{in, addr(w), in, 0, n, 0, c.eps}, tokens);
    gpu_.barrier();
  };
  auto read = [&](const std::string &weights, const std::string &scale, uint64_t dst) {
    gpu_.dispatch(pipe_.at("hc"), Hc{streams, addr(weights), 0, dst, 0, H}, H / 256, tokens);
    gpu_.barrier();
    norm(dst, scale, H);
  };
  auto write = [&](const std::string &part, uint64_t extra = 0) {
    Hc hc{streams, addr(part + "_write.weight"), addr(part + "_mix.weight"), R("update"), extra, H};
    gpu_.dispatch(pipe_.at("hc"), hc, H / 256, tokens);
    gpu_.barrier();
  };
  auto activate = [&](uint32_t count) {
    gpu_.barrier();
    gpu_.dispatch(pipe_.at("relu2"), ff, tokens * count / 256);
    gpu_.barrier();
  };
  gpu_.begin();
  for (uint32_t t = 0; t < tokens; ++t)
    for (uint32_t r = 0; r < 3; ++r)
      gpu_.copy(io_, t * H * 4, scratch_, off_.at("streams") + (3 * t + r) * H * 4, H * 4);
  gpu_.barrier();
  const uint32_t last = stopAfter < 0 ? c.layers - 1 : uint32_t(stopAfter);
  uint32_t gdp = 0, mqa = 0;
  for (uint32_t i = 0; i <= last; ++i) {
    const auto p = "blk." + std::to_string(i) + ".";
    const bool routed = c.expertWidths[i] != 0;
    std::array<uint32_t, maxBatch * nemo::topK> selected;
    if (routed) {
      // Both the gate and latent projection consume the PRE-mixer shortcut.
      // Fence also retires the preceding layer's cache/table accesses.
      read(p + "hc_moe_read.weight", p + "ffn_pre_exp_norm.weight", shortcut);
      nemo_mat(p + "ffn_gate_inp.weight", shortcut, io_.address + offsetof(Host, router), tokens);
      gpu_.host_barrier();
      gpu_.submit_wait();
      auto bias = ck_.tensor(p + "exp_probs_b.bias");
      for (uint32_t t = 0; t < tokens; ++t) {
        auto chosen = nemo::route(host->router[t], reinterpret_cast<const float *>(bias.data), c.routeScale, host->weights[t]);
        std::copy(chosen.begin(), chosen.end(), selected.begin() + t * nemo::topK);
      }
      gpu_.begin();
      gpu_.barrier();
      nemo_mat(p + "ffn_latent_down.weight", shortcut, R("latent"), tokens);
    }
    read(p + "hc_attn_read.weight", p + "attn_norm.weight", x);
    nemo_mixer(p, c.fullAttention[i], c.fullAttention[i] ? mqa++ : gdp++, tokens);
    write(p + "hc_attn");
    if (routed || c.denseWidths[i]) {
      read(p + "hc_ffn_read.weight", p + "ffn_norm.weight", x);
      if (!routed) {
        nemo_mat(p + "ffn_up.weight", x, ff, tokens);
        activate(c.denseWidths[i]);
        nemo_mat(p + "ffn_down.weight", ff, R("update"), tokens);
      } else {
        nemo_mat(p + "ffn_up_shexp.weight", x, ff, tokens);
        activate(F);
        nemo_mat(p + "ffn_down_shexp.weight", ff, R("shared"), tokens);
        // While the GPU runs GDP/MQA and the shared FFN, fetch only misses.
        gpu_.submit();
        auto t = Clock::now();
        const uint32_t slots = tokens * nemo::topK;
        nemo::ExpertPlan plan;
        try {
          const std::span<const uint32_t> routes(selected.data(), slots);
          if (grouped) plan = nemo::group_experts(routes, {host->order, slots});
          else plan.tiles.back() = slots;
          expertCache_->fetch(i, routes, host->up, host->down);
        } catch (...) {
          gpu_.wait();
          throw;
        }
        readMs += std::chrono::duration<double, std::milli>(Clock::now() - t).count();
        gpu_.wait();
        gpu_.begin();
        gpu_.barrier();
        // Both projections use the same permutation. Every bin writes disjoint
        // token/rank slots, so no extra barriers or reorder passes are needed.
        auto project = [&](const char *name, uint64_t input, uint64_t output, size_t table, uint32_t share) {
          const auto &w = ck_.weight(p + name);
          const uint32_t rows = uint32_t(w.n / w.expertCount), k = uint32_t(w.k);
          uint32_t base = 0;
          for (size_t bin = 0; bin < plan.tiles.size(); ++bin) {
            if (!plan.tiles[bin]) continue;
            const uint32_t width = plan.widths[bin], count = plan.tiles[bin] * width;
            const uint64_t order = grouped ? io_.address + offsetof(Host, order) + base * 4 : 0;
            Gemv args{io_.address + table, input, output, order, k, rows, w.ggmlRowBytes, share, k, rows, count};
            auto key = (width == 4 ? "tile" : width == 2 ? "pair" : "") + std::to_string(w.ggmlType);
            gpu_.dispatch(pipe_.at(key), args, (rows + 7) / 8, plan.tiles[bin]);
            base += count;
          }
        };
        for (auto count : plan.tiles) expertTiles += count;
        project("ffn_up_exps.weight", R("latent"), ff, offsetof(Host, up), nemo::topK);
        activate(F * nemo::topK);
        project("ffn_down_exps.weight", ff, R("down"), offsetof(Host, down), 1);
        gpu_.barrier();
        Sum sum{R("down"), io_.address + offsetof(Host, weights), 0, R("latent"), D, nemo::topK};
        gpu_.dispatch(pipe_.at("sum"), sum, (D + 1023) / 1024, tokens);
        gpu_.barrier();
        norm(R("latent"), p + "ffn_routed_norm.weight", D);
        nemo_mat(p + "ffn_latent_up.weight", R("latent"), R("update"), tokens);
      }
      gpu_.barrier();
      write(p + "hc_ffn", routed ? R("shared") : 0);
    }
    if (opt_.trace) {
      gpu_.copy(scratch_, off_.at("streams"), io_, traceOff + i * 3 * H * 4, 3 * H * 4);
      gpu_.barrier();
    }
  }
  if (stopAfter >= 0) gpu_.copy(scratch_, off_.at("streams"), io_, 0, 3 * H * 4);
  else if (logits) {
    read("hc_head_read.weight", "output_norm.weight", x);
    nemo_mat("output.weight", x + (tokens - 1) * H * 4, io_.address + ioLogitsOff_);
  }
  gpu_.host_barrier();
  gpu_.submit_wait();
  pos_ += tokens;
  if (opt_.timing) {
    timing_["total"] = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    timing_["expert fetch (overlap)"] = readMs;
    const auto &stats = expertCache_->stats;
    if (grouped) std::fprintf(stderr, "expert tiles: %u for %llu routes\n", expertTiles,
        (unsigned long long)(stats.hits + stats.misses - before.hits - before.misses));
    std::fprintf(stderr, "experts: %llu hits, %llu misses, %.2f MiB\n", (unsigned long long)(stats.hits - before.hits),
                 (unsigned long long)(stats.misses - before.misses), double(stats.bytes - before.bytes) / (1u << 20));
  }
  auto *data = static_cast<float *>(io_.map);
  if (opt_.trace) trace_.assign(data + traceOff/4, data + traceOff/4 + (last+1)*3*H);
  if (stopAfter >= 0) return {data, data + 3*H};
  if (!logits) return {};
  lastLogits_.assign(data + ioLogitsOff_/4, data + ioLogitsOff_/4 + c.vocab);
  if (!std::all_of(lastLogits_.begin(), lastLogits_.end(), [](float v) { return std::isfinite(v); }))
    throw sq::Error("non-finite NemoChonk logits; verify the GGUF checksum");
  return lastLogits_;
}

} // namespace eng
