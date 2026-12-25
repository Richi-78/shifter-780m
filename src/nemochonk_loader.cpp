// Mistral 5 Nano text trunk. Keep GGUF names, block types and file offsets;
// neither the expert stacks nor the embedding table are copied at load time.
#include "checkpoint.hpp"
#include "ggml_ref.hpp"
#include "nemo_router.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace sq {

void Checkpoint::load_nemochonk(const std::map<std::string, GgufTensor> &tensors) {
  auto values = [&](const std::string &key, size_t count) -> const std::vector<double> & {
    const auto it = ggufKv_.find("nemochonk." + key);
    if (it == ggufKv_.end() || it->second.size() != count)
      throw Error("missing or malformed GGUF key nemochonk." + key);
    return it->second;
  };
  auto scalar = [&](const std::string &key) { return values(key, 1).front(); };
  auto integer = [&](const std::string &key) {
    double n = scalar(key);
    if (!(n > 0 && n <= UINT32_MAX && std::floor(n) == n)) throw Error("invalid nemochonk." + key);
    return uint32_t(n);
  };
  auto positive = [&](const std::string &key) {
    float f = float(scalar(key));
    if (!(f > 0 && std::isfinite(f))) throw Error("invalid nemochonk." + key);
    return f;
  };
  auto &c = config_;
  c.modelType = "nemochonk";
  c.layers = integer("block_count");
  c.hidden = integer("embedding_length");
  c.vocab = c.unpaddedVocab = integer("vocab_size");
  c.contextLength = integer("context_length");
  c.hcCount = integer("hyper_connection.count");
  c.heads = integer("attention.head_count");
  c.kvHeads = 1;
  c.headDim = integer("attention.key_length");
  c.eps = positive("attention.layer_norm_rms_epsilon");
  c.indexerEps = positive("attention.layer_norm_epsilon");
  c.indexerHeads = integer("attention.indexer.head_count");
  c.indexerHeadDim = integer("attention.indexer.key_length");
  c.indexerBudget = integer("attention.indexer.top_k");
  c.linKeyHeads = c.linValueHeads = integer("ssm.group_count");
  c.linKeyDim = integer("ssm.state_size");
  c.linValueDim = 64;
  c.convKernel = integer("ssm.conv_kernel");
  if (ggufKv_.count("nemochonk.ssm.decay_min")) c.decayMin = float(scalar("ssm.decay_min"));
  c.experts = integer("expert_count");
  c.topK = integer("expert_used_count");
  c.moeLatent = integer("moe_latent_size");
  c.routeScale = positive("expert_weights_scale");
  if (ggufKv_.count("nemochonk.nextn_predict_layers") && scalar("nextn_predict_layers") != 0)
    throw Error("NemoChonk: use the text trunk without MTP");
  // The GDP, HC, indexer and attention shaders specialize on these dimensions.
  if (c.layers > 128 || c.hidden != 3072 || c.vocab > 262144 || c.hcCount != 3 || c.heads != 16 ||
      c.headDim != 256 || integer("attention.value_length") != c.headDim || c.indexerHeads != 4 ||
      c.indexerHeadDim != 128 || c.indexerBudget > 2048 || c.linKeyDim != 128 || c.linKeyHeads != 24 ||
      integer("ssm.time_step_rank") != c.linKeyHeads || integer("ssm.inner_size") != 1536 ||
      c.convKernel != 4 || !std::isfinite(c.decayMin) || c.decayMin > 0 || c.moeLatent != 768)
    throw Error("unsupported NemoChonk Nano geometry");
  if (c.experts != eng::nemo::experts || c.topK != eng::nemo::topK || integer("expert_shared_count") != 1 ||
      integer("expert_gating_func") != 2 || scalar("expert_weights_norm") != 1 ||
      ggufKvStr_["nemochonk.router_bias_space"] != "score")
    throw Error("expected NemoChonk sigmoid score-bias routing, normalized top-10 of 512 + 1 shared");

  // File offsets, not the next tensor's offset or the filename, determine the
  // expert addresses. Reject aliasing or unaligned data before binding buffers.
  std::vector<std::pair<const uint8_t *, uint64_t>> ranges;
  for (const auto &[name, tensor] : tensors) {
    if (uintptr_t(tensor.data) % 4) throw Error("unaligned NemoChonk tensor: " + name);
    ranges.emplace_back(tensor.data, tensor.bytes);
  }
  std::sort(ranges.begin(), ranges.end());
  for (size_t j = 1; j < ranges.size(); ++j)
    if (ranges[j-1].first + ranges[j-1].second > ranges[j].first) throw Error("overlapping NemoChonk tensors");

  uint64_t expertBytes = 0;
  auto add = [&](const std::string &name, std::vector<uint64_t> shape, bool matrix = false) {
    auto it = tensors.find(name);
    if (it == tensors.end()) throw Error("GGUF has no " + name);
    const auto &g = it->second;
    if (g.dims != shape) throw Error("unexpected NemoChonk shape: " + name);
    const auto info = ggml_ref::info(g.type);
    const bool stack = shape.size() == 3;
    const bool plain = g.type == ggml_ref::BF16 || g.type == ggml_ref::F32;
    const bool supported = matrix ? (plain || info.gpu) : (stack ? info.gpu : g.type == ggml_ref::F32);
    if (!g.bytes || !supported)
      throw Error("unsupported NemoChonk type " + std::to_string(g.type) + " for " + name);
    if (name.ends_with("_mix.weight")) {
      // A downloaded file can have its final size but still contain large
      // zero-filled ranges. HC retention must have a nonzero diagonal.
      float mix[9];
      std::memcpy(mix, g.data, sizeof(mix));
      for (int j : {0, 4, 8})
        if (!(mix[j] > 0 && mix[j] <= 1))
          throw Error("invalid NemoChonk retention in " + name + "; check the GGUF SHA-256 (incomplete or corrupt download)");
    }
    direct_[name] = {g.data, size_t(g.bytes)};
    auto &w = weights_[name];
    w.name = w.core = name;
    w.codec = g.type == ggml_ref::F32 ? Codec::F32 : g.type == ggml_ref::BF16 ? Codec::BF16 : Codec::GGML;
    w.ggmlType = g.type;
    w.k = shape[0];
    w.ggmlRowBytes = uint32_t(ggml_ref::row_bytes(g.type, w.k));
    w.n = g.bytes / w.ggmlRowBytes;
    if (stack) {
      w.expertCount = c.experts;
      expertBytes += g.bytes;
    }
  };
  const uint32_t H = c.hidden, D = c.moeLatent, E = c.experts;
  add("token_embd.weight", {H, c.vocab}, true);
  ggufEmbed_ = tensors.at("token_embd.weight").data;
  ggufEmbedType_ = tensors.at("token_embd.weight").type;
  add("output.weight", {H, c.vocab}, true);
  add("output_norm.weight", {H});
  add("hc_head_read.weight", {3});
  const auto &kv = values("attention.head_count_kv", c.layers);
  const auto &ff = values("feed_forward_length", c.layers);
  const auto &moe = values("expert_feed_forward_length", c.layers);
  for (uint32_t i = 0; i < c.layers; ++i) {
    const std::string p = "blk." + std::to_string(i) + ".";
    if ((kv[i] != 0 && kv[i] != 1) || (ff[i] != 0 && ff[i] != 12288) ||
        (moe[i] != 0 && moe[i] != 4096) || (moe[i] && ff[i]))
      throw Error("unsupported NemoChonk layer configuration at " + p);
    c.fullAttention.push_back(kv[i] == 1);
    c.denseWidths.push_back(uint32_t(ff[i]));
    c.expertWidths.push_back(uint32_t(moe[i]));
    auto hc = [&](const std::string &part) {
      add(p + part + "_norm.weight", {H});
      add(p + "hc_" + part + "_read.weight", {3});
      add(p + "hc_" + part + "_write.weight", {3});
      add(p + "hc_" + part + "_mix.weight", {3, 3});
    };
    auto mat = [&](const std::string &name, uint32_t in, uint32_t out) {
      add(p + name + ".weight", {in, out}, true);
    };
    hc("attn");
    if (!kv[i]) {
      mat("attn_q", H, 3072);
      mat("attn_k", H, 9216);
      mat("attn_v", H, 4608);
      mat("attn_gate", H, 1536);
      mat("attn_output", 1536, H);
      mat("ssm_alpha", H, 24);
      mat("ssm_beta", H, 72);
      add(p + "ssm_conv1d.weight", {4, 16896});
      add(p + "ssm_a.weight", {24});
      add(p + "ssm_dt.bias", {24});
      add(p + "ssm_norm.weight", {1536});
    } else {
      mat("attn_q", H, 4096);
      mat("attn_k", H, 256);
      mat("attn_v", H, 256);
      mat("attn_output", 4096, H);
      mat("indexer.attn_q_b", H, 512);
      mat("indexer.attn_k", H, 128);
      mat("indexer.proj", H, 4);
      for (auto suffix : {"weight", "bias"}) {
        add(p + "indexer.q_norm." + suffix, {H});
        add(p + "indexer.k_norm." + suffix, {128});
      }
    }
    if (!ff[i] && !moe[i]) continue;
    hc("ffn");
    if (ff[i]) {
      mat("ffn_up", H, uint32_t(ff[i]));
      mat("ffn_down", uint32_t(ff[i]), H);
      continue;
    }
    const uint32_t F = c.sharedFf = c.expertFf = uint32_t(moe[i]);
    add(p + "hc_moe_read.weight", {3});
    add(p + "ffn_pre_exp_norm.weight", {H});
    add(p + "ffn_routed_norm.weight", {D});
    add(p + "exp_probs_b.bias", {E});
    mat("ffn_gate_inp", H, E);
    mat("ffn_latent_down", H, D);
    mat("ffn_latent_up", D, H);
    mat("ffn_up_shexp", H, F);
    mat("ffn_down_shexp", F, H);
    add(p + "ffn_up_exps.weight", {D, F, E});
    add(p + "ffn_down_exps.weight", {F, D, E});
  }
  const auto attn = std::count(c.fullAttention.begin(), c.fullAttention.end(), true);
  if (!expertBytes || !attn || attn == c.layers) throw Error("incomplete NemoChonk hybrid trunk");
  std::fprintf(stderr, "nemochonk: %u blocks (%zu GDP, %zu MQA), %zu MoE top-%u/%u; %.3f GiB routed, %.2f MiB/token\n",
               c.layers, size_t(c.layers - attn), size_t(attn),
               size_t(std::count(c.expertWidths.begin(), c.expertWidths.end(), c.expertFf)), c.topK, c.experts,
               double(expertBytes) / (1ull << 30), double(expertBytes / c.experts * c.topK) / (1u << 20));
}

} // namespace sq
