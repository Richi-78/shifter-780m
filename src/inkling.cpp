// Inkling-2-Mini (inkling2_loop_text) decode and batched prefill on Vulkan.
#include "model.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace eng {

namespace {
struct QuantPush { uint64_t x, signs, scaleIn, sel, scaleMap, tok, out; uint32_t K, xStride, rowBase, rowStride, outStride; float beta, lb; };
struct GemvI8Push { uint64_t w, a8, scaleOut, out, sel; uint32_t K, rows, a8Stride, outStride; };
struct GemvI8BPush { uint64_t w, a8, scaleOut, out_; uint32_t K, rows, a8Stride, outStride; };
struct GemvShi4Push { uint64_t w, corr, a8, scaleOut, out, sel; uint32_t K, rowsPerExpert, a8Stride, outStride; };
struct GemvShi4BPush { uint64_t w, corr, a8, scaleOut, out_, actExp, cntBuf, offBuf; uint32_t K, rowsPerExpert, a8Stride, outStride, T; };
struct NormPush { uint64_t x, w, y, gate; uint32_t n, offset; float eps; };
struct Bf16Push { uint64_t w, x, y; uint32_t K, rows; };
struct Bf16BPush { uint64_t w, x, y; uint32_t K, rows, T; };
struct GemmPush { uint64_t w, a8, scaleOut, y, cnt, off, corr, tiles; uint32_t K, rows, rowsPerExpert, rowBase, T, ldy, yCol, wuStride, wuRow0; };
struct H128Push { uint64_t x, signs, y; uint32_t K; };
struct GroupPush { uint64_t sel, cnt, off, tok, exp, pos, ind, tiles; uint32_t T, K, E, gxGu, gxDn, tm; };
struct GroupSmallPush { uint64_t sel, cnt, off, tok, exp, pos, actExp, ind; uint32_t T, K, E, gxGu, gxDn; };

struct MixPush { uint64_t states[6], queries, out_; uint32_t M, Q, H; float eps; };
struct CtrlPrepPush { uint64_t cur, msg, out_; uint32_t H, msgQ, msgStride; float eps; };
struct CtrlApplyPush { uint64_t h, wGain, wForget, cur, msg, out_; uint32_t H, rank, msgQ, msgStride; };
struct CtrlGemmPush { uint64_t h, wGain, wForget, cur, msg, out_; uint32_t H, rank, msgQ, T; };
struct SconvPush { uint64_t x, w, ring, dyn, add_, out_; uint32_t C, T, xStride, dynHeads; float invDenom; };
struct SconvSavePush { uint64_t x, ring, histOut; uint32_t C, T, xStride, histStride; };
struct InkAttnPrepPush {
  uint64_t qIn, kIn, vIn, rIn, qClip, relClip, qOut, rOut, kcache, vcache;
  uint32_t nh, nkv, hd, dRel, pos0, capacity, qStride, kStride, vStride, rStride, useTau, logFloor;
  float eps, qkClip, relClipThr, logAlpha;
};
struct InkAttnPush {
  uint64_t q, r, sinks, relBias, kcache, vcache, part;
  uint32_t nh, nkv, pos0, capacity, chunks, swa, extent, chunk0;
};
struct InkAttnFaPush {
  uint64_t qh, r, sinks, relBias, kcache, vcache, gate, out_;
  uint32_t nh, nkv, pos0, capacity, T, swa, extent, pad_;
};
struct InkAttnMergePush { uint64_t part, gate, out_; uint32_t chunks, nh, hd; };
struct InkTopkPush { uint64_t logits, bias, sel, wts; uint32_t E, K; float routeScale; };
struct SituPush { uint64_t gu, act; uint32_t F; float beta, lb; };
struct MoeSumPush { uint64_t yd, wts, pos, out_; uint32_t n, K; };
struct SoftcapPush { uint64_t x; uint32_t n; float cap; };

constexpr uint32_t Rec = 4608;
constexpr uint32_t A8Slots = 16;
constexpr uint32_t AttnChunk = 128;
constexpr uint32_t AttnGroup = 16;
constexpr uint64_t WuBytes = 12288ull * 2048;

std::string BT(uint32_t i) { return "blk." + std::to_string(i) + "."; }
std::string TT(uint32_t i) { return "text.layers." + std::to_string(i) + "."; }
} // namespace

void Model::inkling_init(const std::filesystem::path &spv) {
  const auto &c = ck_.config();
  if (c.hidden % 128 || c.expertFf % 128 || c.headDim != 128 || c.heads / c.kvHeads != 3 ||
      c.convKernel != 4 || c.experts != 128 || c.topK > A8Slots)
    throw sq::Error("inkling2_loop geometry differs from kernels' assumptions");

  inkSlots_ = c.layers + (c.loopPasses > 1 ? (c.loopPasses - 1) * (c.loopEnd - c.loopStart) : 0u);
  kvElemBytes_ = c.headDim * 2u; // 256 B per KV head per position (F16)
  mtpEnabled_ = opt_.mtp || opt_.specK > 0 || !opt_.draft.empty();

  auto mk = [&](const char *name, uint32_t push, std::vector<uint32_t> spec = {}) {
    return gpu_.pipeline(spv / (std::string(name) + ".spv"), push, std::move(spec));
  };
  for (uint32_t k : {c.expertFf, c.hidden, c.heads * c.headDim}) {
    if (k % 128 == 0) {
      uint32_t cb = (k == 2304u || k == 3072u) ? 3u : 1u;
      pipe_["quant_" + std::to_string(k)] = mk("quant", sizeof(QuantPush), {k / (4u * cb), 0u, 0u, 128u, cb});
      pipe_["quant_h_" + std::to_string(k)] = mk("quant", sizeof(QuantPush), {k / (4u * cb), 0u, 1u, 128u, cb});
    }
  }
  pipe_["quant_situ_" + std::to_string(c.expertFf)] =
      mk("quant", sizeof(QuantPush), {c.expertFf / 4u, 2u, 0u, 128u, 1u});
  pipe_["quant_situ_h_" + std::to_string(c.expertFf)] =
      mk("quant", sizeof(QuantPush), {c.expertFf / 4u, 2u, 1u, 128u, 1u});
  pipe_["h128_rot"] = mk("h512_rot", sizeof(H128Push), {c.hidden / 4u, 0u, 128u});
  pipe_["h128_rot_h"] = mk("h512_rot", sizeof(H128Push), {c.hidden / 4u, 1u, 128u});
  pipe_["gemv_i8"] = mk("gemv_i8", sizeof(GemvI8Push));
  for (uint32_t bt = 2; bt <= 8; ++bt)
    pipe_["gemv_i8_b" + std::to_string(bt)] = mk("gemv_i8_b", sizeof(GemvI8BPush), {bt});
  pipe_["shi4_32"] = mk("gemv_shi4", sizeof(GemvShi4Push), {32u});
  pipe_["shi4_8"] = mk("gemv_shi4", sizeof(GemvShi4Push), {8u});
  pipe_["shi4_4"] = mk("gemv_shi4", sizeof(GemvShi4Push), {4u});
  pipe_["shi4_b8_h"] = mk("gemv_shi4_b", sizeof(GemvShi4BPush), {8u, 8u, 1u});
  pipe_["shi4_b4_h"] = mk("gemv_shi4_b", sizeof(GemvShi4BPush), {4u, 8u, 1u});
  pipe_["gemm8_32"] = mk("gemm", sizeof(GemmPush), {8u, 32u, 0u});
  pipe_["gemm_i8_128"] = mk("gemm_i8", sizeof(GemmPush), {2u, 0u});
  pipe_["gemm14_16"] = mk("gemm", sizeof(GemmPush), {14u, 16u, 0u});
  pipe_["gemm14_32"] = mk("gemm", sizeof(GemmPush), {14u, 32u, 0u});
  pipe_["gemm14_32_h"] = mk("gemm", sizeof(GemmPush), {14u, 32u, 1u});
  pipe_["gemm128_14"] = mk("gemm_sq128", sizeof(GemmPush), {14u, 0u});
  pipe_["gemm128_14_h"] = mk("gemm_sq128", sizeof(GemmPush), {14u, 1u});
  pipe_["rmsnorm_f32"] = mk("rmsnorm", sizeof(NormPush), {1u});
  pipe_["gemv_bf16"] = mk("gemv_bf16", sizeof(Bf16Push), {0u});
  pipe_["gemv_f32"] = mk("gemv_bf16", sizeof(Bf16Push), {1u});
  pipe_["gemm_bf16"] = mk("gemm_bf16", sizeof(Bf16BPush), {0u});
  pipe_["gemm_f32"] = mk("gemm_bf16", sizeof(Bf16BPush), {1u});
  pipe_["outlier_union"] = mk("outlier_union", 24);
  pipe_["outlier_gather"] = mk("outlier_gather", 40);
  pipe_["group"] = mk("group", sizeof(GroupPush));
  pipe_["group_small"] = mk("group_small", sizeof(GroupSmallPush));
  pipe_["logprob"] = mk("logprob", 32);

  pipe_["inkling_mix"] = mk("inkling_mix", sizeof(MixPush), {0u});
  pipe_["inkling_mix_1"] = mk("inkling_mix", sizeof(MixPush), {1u});
  pipe_["inkling_mix_3"] = mk("inkling_mix", sizeof(MixPush), {3u});
  pipe_["inkling_mix_4"] = mk("inkling_mix", sizeof(MixPush), {4u});
  pipe_["inkling_ctrl_prep"] = mk("inkling_ctrl_prep", sizeof(CtrlPrepPush));
  pipe_["inkling_ctrl_apply"] = mk("inkling_ctrl_apply", sizeof(CtrlApplyPush));
  pipe_["inkling_ctrl_gemm"] = mk("inkling_ctrl_gemm", sizeof(CtrlGemmPush));
  pipe_["inkling_sconv"] = mk("inkling_sconv", sizeof(SconvPush));
  pipe_["inkling_sconv_b"] = mk("inkling_sconv_b", sizeof(SconvPush));
  pipe_["inkling_sconv_save"] = mk("inkling_sconv_save", sizeof(SconvSavePush));
  pipe_["inkling_attn_prep"] = mk("inkling_attn_prep", sizeof(InkAttnPrepPush), {0u});
  pipe_["inkling_attn_prep_h"] = mk("inkling_attn_prep", sizeof(InkAttnPrepPush), {1u});
  pipe_["inkling_attn"] = mk("inkling_attn", sizeof(InkAttnPush));
  pipe_["inkling_attn_fa"] = mk("inkling_attn_fa", sizeof(InkAttnFaPush));
  pipe_["inkling_attn_merge"] = mk("inkling_attn_merge", sizeof(InkAttnMergePush));
  pipe_["inkling_topk"] = mk("inkling_topk", sizeof(InkTopkPush));
  pipe_["inkling_situ"] = mk("inkling_situ", sizeof(SituPush));
  pipe_["inkling_moe_sum"] = mk("inkling_moe_sum", sizeof(MoeSumPush), {0u});
  pipe_["inkling_moe_sum_h"] = mk("inkling_moe_sum", sizeof(MoeSumPush), {1u});
  pipe_["inkling_softcap"] = mk("inkling_softcap", sizeof(SoftcapPush));

  inkling_upload_weights();

  // Scratch for decode (T = 1).
  const uint32_t H = c.hidden, F = c.expertFf, E = c.topK;
  const uint32_t qDim = c.heads * c.headDim, kvDim = c.kvHeads * c.headDim;
  const uint32_t rDim = c.heads * c.dRel;
  const uint32_t maxChunks = (opt_.capacity + AttnChunk - 1) / AttnChunk;
  uint64_t at = 0;
  auto sreg = [&](const char *name, uint64_t bytes) {
    off_[name] = at;
    at += (bytes + 255) & ~uint64_t(255);
  };
  sreg("x", H * 4);
  sreg("xn", H * 4);
  sreg("a8", uint64_t(A8Slots) * Rec);
  sreg("q_in", qDim * 4);
  sreg("k_in", kvDim * 4);
  sreg("v_in", kvDim * 4);
  sreg("g_in", qDim * 4);
  sreg("r_in", rDim * 4);
  sreg("q", qDim * 4);
  sreg("r", rDim * 4);
  sreg("sinks", c.heads * 4);
  sreg("kdyn", c.kvHeads * c.convKernel * 4);
  sreg("vdyn", c.kvHeads * c.convKernel * 4);
  sreg("kconv", kvDim * 4);
  sreg("vconv", kvDim * 4);
  sreg("part", uint64_t(c.heads) * maxChunks * 130 * 4);
  sreg("attn_o", qDim * 4);
  sreg("tmp", H * 4);
  sreg("rlog", c.experts * 4);
  sreg("sel", E * 4);
  sreg("wts", E * 4);
  sreg("gu", E * 2 * F * 4);
  sreg("act", E * F * 4);
  sreg("yd", E * H * 4);
  sreg("mix_out", 4 * H * 4);
  sreg("ctrl_in", 3 * 2 * H * 4);
  sreg("ctrl_h", 3 * std::max<uint32_t>(128u, c.loopGateRank) * 4);
  sreg("ctrl_q", H * 4);
  sreg("ctrl_k", H * 4);
  sreg("ctrl_v", H * 4);
  sreg("blk0", H * 4);
  sreg("blk1", H * 4);
  sreg("blk2", H * 4);
  sreg("blk3", H * 4);
  sreg("prelude", H * 4);
  sreg("bank_out", H * 4);
  sreg("bank2", H * 4);
  sreg("lp", 32 * 4);
  scratch_ = gpu_.alloc(at, "inkling scratch");

  // ShortConv state across all inkSlots_ (48) cache slots.
  const uint64_t convSlotFloats = (c.convKernel - 1) * (2ull * kvDim + 2ull * H);
  const uint64_t convSlotBytes = (convSlotFloats * 4 + 255) & ~uint64_t(255);
  state_ = gpu_.alloc(uint64_t(inkSlots_) * convSlotBytes, "inkling sconv state");
  if (mtpEnabled_) {
    specState_ = gpu_.alloc(uint64_t(MaxVerify) * state_.size, "inkling sconv verify hist");
    specTaps_ = gpu_.alloc(4ull * MaxVerify * H * 4, "inkling verify taps");
  }

  // KV cache (sparse paged on demand).
  uint64_t kvTotalBytes = uint64_t(inkSlots_) * 2 * c.kvHeads * opt_.capacity * kvElemBytes_;
  uint64_t sliceStride = uint64_t(opt_.capacity) * kvElemBytes_;
  if (gpu_.info().sparseBuffer && !std::getenv("ENGINE_EAGER_KV")) {
    vk::Buffer sp = gpu_.alloc_sparse(kvTotalBytes, "inkling kv");
    if (sp.sparseAlign > 0 && (sliceStride % sp.sparseAlign) == 0 &&
        (uint64_t(1024) * kvElemBytes_ % sp.sparseAlign) == 0) {
      kv_ = std::move(sp);
      kvCommitted_ = 0;
    } else {
      gpu_.free(sp);
      kv_ = gpu_.alloc(kvTotalBytes, "inkling kv");
      kvCommitted_ = opt_.capacity;
    }
  } else {
    kv_ = gpu_.alloc(kvTotalBytes, "inkling kv");
    kvCommitted_ = opt_.capacity;
  }

  uint64_t logitsRegion = uint64_t(mtpEnabled_ ? MaxVerify : 1u) * c.vocab * 4;
  ioLogitsOff_ = H * 4 + 256;
  ioEmbedOff_ = (ioLogitsOff_ + logitsRegion + uint64_t(inkSlots_) * H * 4 + 4095) & ~uint64_t(4095);
  io_ = gpu_.alloc_host(ioEmbedOff_ + uint64_t(opt_.chunk) * H * 4, "io");
  inkling_alloc_batch();

  const auto &emb = ck_.weight("text.embed");
  embed_ = ck_.tensor(emb.core).data;
  embedScaleOut_ = ck_.bf16_vector(emb.outputScale);
  embedScaleIn_ = ck_.bf16_vector(emb.inputScale);
  if (!opt_.draft.empty()) {
    const auto &hw = ck_.weight("lm_head");
    uint32_t draftVocab = opt_.mtpVocabSet ? opt_.mtpVocab : 0u;
    dspark_ = std::make_unique<DsparkEngine>(
        opt_.draft, spv, gpu_, ck_, addr(hw.core), addr(hw.outputScale),
        addr("token_embd_norm.weight"), opt_.capacity, draftVocab, opt_.chunk, opt_.verbose);
    dspark_->set_timing(opt_.timing);
  }
  reset();
  if (opt_.verbose)
    std::fprintf(stderr,
                 "inkling2_loop: %u phys / %u slots, resident %.2f GiB, state %.1f MiB, kv %.1f MiB (%u pos%s)\n",
                 c.layers, inkSlots_, gpu_.allocated() / 1073741824.0, state_.size / 1048576.0,
                 kv_.size / 1048576.0, opt_.capacity, kv_.sparse ? ", sparse paged" : "");
}

void Model::inkling_upload_weights() {
  const auto &m = ck_;
  const auto &c = m.config();
  std::vector<std::string> names;
  std::map<std::string, uint64_t> sizes;
  std::map<std::string, std::vector<uint8_t>> padded;

  auto add_tensor = [&](const std::string &t) {
    if (!t.empty() && !sizes.count(t)) {
      names.push_back(t);
      sizes[t] = m.tensor(t).size;
    }
  };
  auto add_weight = [&](const std::string &wname) {
    const auto &w = m.weight(wname);
    add_tensor(w.core);
    add_tensor(w.inputScale);
    add_tensor(w.outputScale);
    add_tensor(w.signs);
    add_tensor(w.corrections);
  };

  for (const char *top : {"token_embd_norm.weight", "output_norm.weight", "output_res_query.weight"})
    add_tensor(top);
  add_weight("lm_head");

  for (uint32_t i = 0; i < c.layers; ++i) {
    const std::string bp = BT(i), tp = TT(i);
    for (const char *s : {"attn_q_clip.weight", "attn_rel_clip.weight", "attn_sink_proj.weight",
                          "attn_k_conv.weight", "attn_v_conv.weight", "attn_post_conv.weight",
                          "ffn_post_conv.weight", "ffn_norm.weight", "ffn_res_query.weight",
                          "ffn_gate_inp.weight", "exp_probs_b.bias"})
      add_tensor(bp + s);

    // Pad attn_rel_bias with one trailing zero row of dRel floats for out-of-window lookup.
    std::string rbName = bp + "attn_rel_bias.weight";
    auto rbBytes = m.tensor(rbName);
    std::vector<uint8_t> rbPad(rbBytes.size + c.dRel * 4, 0);
    std::memcpy(rbPad.data(), rbBytes.data, rbBytes.size);
    names.push_back(rbName);
    sizes[rbName] = rbPad.size();
    padded[rbName] = std::move(rbPad);

    if (i > 0) add_tensor(bp + "attn_res_query.weight");
    if (c.isSwa[i]) {
      add_tensor(bp + "attn_norm.weight");
    } else {
      for (const char *s : {"attn_q_inp_norm.weight", "attn_k_inp_norm.weight", "attn_v_inp_norm.weight",
                            "attn_k_conv_proj.weight", "attn_v_conv_proj.weight"})
        add_tensor(bp + s);
    }
    if (i >= c.loopStart && i < c.loopEnd) {
      add_tensor(bp + "loop_msg_query.weight");
      for (const char *cn : {"q", "k", "v", "ffn"})
        for (const char *kn : {"_ctrl_down.weight", "_ctrl_gain.weight", "_ctrl_forget.weight"})
          add_tensor(bp + "loop_" + cn + kn);
    }
    for (const char *aw : {"attention.q", "attention.k", "attention.v", "attention.gate", "attention.rel",
                           "attention.output", "moe.experts.0.gate", "moe.experts.0.down"})
      add_weight(tp + aw);
  }

  for (uint32_t i = 0; i < c.layers; ++i)
    for (const char *s : {"moe.experts.0.gate", "moe.experts.0.down"}) {
      const auto &w = m.weight(TT(i) + s);
      auto map = expert_scale_rows(w);
      vk::Buffer b = gpu_.alloc(map.size() * 4, "scale map");
      gpu_.upload(b, 0, map.data(), map.size() * 4);
      scaleMaps_[w.name] = b;
    }

  const uint64_t cap = 1ull << 30;
  std::vector<std::string> order = names;
  std::stable_sort(order.begin(), order.end(),
                   [&](const std::string &a, const std::string &b) { return sizes[a] > sizes[b]; });
  std::vector<uint64_t> used, capOf;
  for (auto &n : order) {
    uint64_t sz = (sizes[n] + 64 + 255) & ~uint64_t(255);
    uint32_t a = 0;
    while (a < used.size() && used[a] + sz > capOf[a]) ++a;
    if (a == used.size()) {
      used.push_back(0);
      capOf.push_back(std::max(cap, sz));
    }
    weights_[n] = {a, used[a], sizes[n]};
    used[a] += sz;
  }
  for (std::size_t a = 0; a < used.size(); ++a)
    arenas_.push_back(gpu_.alloc(used[a], "inkling arena"));
  for (auto &n : names) {
    const Placed &pl = weights_[n];
    if (auto it = padded.find(n); it != padded.end()) {
      gpu_.upload(arenas_[pl.arena], pl.off, it->second.data(), it->second.size());
    } else {
      auto b = m.tensor(n);
      gpu_.upload(arenas_[pl.arena], pl.off, b.data, b.size);
    }
  }
}

void Model::inkling_alloc_batch() {
  const auto &c = ck_.config();
  const uint64_t B = std::max<uint64_t>(opt_.chunk, MaxVerify), H = c.hidden, E = c.topK, F = c.expertFf;
  const uint64_t qDim = c.heads * c.headDim, kvDim = c.kvHeads * c.headDim, rDim = c.heads * c.dRel;
  const uint32_t maxChunks = (opt_.capacity + AttnChunk - 1) / AttnChunk;
  uint64_t at = 0;
  auto breg = [&](const char *name, uint64_t bytes) {
    boff_[name] = at;
    at += (bytes + 255) & ~uint64_t(255);
  };
  breg("x", B * H * 4);
  breg("xn", B * H * 4);
  breg("xrot", B * H * 4);
  breg("recd", std::max<uint64_t>(4 * B, 5 * MaxVerify) * Rec);
  breg("ucols", 2 * 4 * (4096 + 1));
  breg("wu", WuBytes);
  breg("rece", E * B * Rec);
  breg("q_in", B * qDim * 4);
  breg("k_in", B * kvDim * 4);
  breg("v_in", B * kvDim * 4);
  breg("g_in", B * qDim * 4);
  breg("r_in", B * rDim * 4);
  breg("q", B * qDim * 4);
  breg("r", B * rDim * 4);
  breg("sinks", B * c.heads * 4);
  breg("kdyn", B * c.kvHeads * c.convKernel * 4);
  breg("vdyn", B * c.kvHeads * c.convKernel * 4);
  breg("kconv", B * kvDim * 4);
  breg("vconv", B * kvDim * 4);
  breg("part", uint64_t(AttnGroup) * c.heads * maxChunks * 130 * 4);
  breg("attn_o", B * qDim * 4);
  breg("tmp", B * H * 4);
  breg("rlog", B * c.experts * 4);
  breg("sel", B * E * 4);
  breg("wts", B * E * 4);
  breg("cnt", std::max<uint32_t>(256u, c.experts) * 4);
  breg("off", std::max<uint32_t>(256u, c.experts) * 4);
  breg("actExp", c.experts * 4);
  breg("tiles", (c.experts + (B * E) / 64 + 64) * 4);
  breg("ind", 6 * 4);
  breg("rtok", B * E * 4);
  breg("rexp", B * E * 4);
  breg("pos", B * E * 4);
  breg("gu", B * E * 2 * F * 4);
  breg("act", B * E * F * 4);
  breg("yd", B * E * H * 4);
  breg("mix_out", B * 4 * H * 4);
  breg("ctrl_in", B * 2 * H * 4);
  breg("ctrl_h", B * std::max<uint32_t>(128u, c.loopGateRank) * 4);
  breg("ctrl_q", B * H * 4);
  breg("ctrl_k", B * H * 4);
  breg("ctrl_v", B * H * 4);
  breg("blk0", B * H * 4);
  breg("blk1", B * H * 4);
  breg("blk2", B * H * 4);
  breg("blk3", B * H * 4);
  breg("prelude", B * H * 4);
  breg("bank_out", B * H * 4);
  breg("bank2", B * H * 4);
  batch_ = gpu_.alloc(at, "inkling prefill batch");
}

void Model::inkling_dense_proj(const std::string &wname, uint64_t in, uint32_t T, uint64_t y,
                               bool useGemm, uint32_t K, uint32_t N, bool f32W) {
  if (useGemm && T >= 16) {
    Bf16BPush p{addr(wname), in, y, K, N, T};
    gpu_.dispatch(pipe_[f32W ? "gemm_f32" : "gemm_bf16"], p, (N + 63) / 64, (T + 63) / 64);
  } else {
    Bf16Push p{addr(wname), in, y, K, N};
    gpu_.dispatch(pipe_[f32W ? "gemv_f32" : "gemv_bf16"], p, (N + 3) / 4, T);
  }
}

void Model::inkling_quant_linear(const std::string &wname, uint64_t in, uint32_t T, uint64_t y,
                                 bool batchMode) {
  if (!batchMode) {
    record_linear(wname, in, y, 0);
  } else {
    batch_linear(wname, in, T, y, uint32_t(ck_.weight(wname).n));
    // batch_linear reuses scratch regions (recd, ucols, wu); isolate back-to-back calls.
    gpu_.barrier();
  }
}

void Model::inkling_layer(uint32_t slot, uint32_t phys, uint32_t T, uint32_t pos0, uint64_t xAddr,
                          std::vector<uint64_t> &blocks, uint64_t msgAddr, bool batchMode,
                          bool verifyMode, uint64_t specRingBase, uint64_t specRingStride) {
  const auto &c = ck_.config();
  const uint32_t H = c.hidden, F = c.expertFf, E = c.topK;
  const uint32_t qDim = c.heads * c.headDim, kvDim = c.kvHeads * c.headDim, rDim = c.heads * c.dRel;
  const std::string bp = BT(phys), tp = TT(phys);

  auto S = [&](const char *n) -> uint64_t {
    return batchMode ? (batch_.address + boff_[n]) : (scratch_.address + off_[n]);
  };
  const vk::Buffer &buf = batchMode ? batch_ : scratch_;
  auto bufOff = [&](const char *n) -> uint64_t { return batchMode ? boff_[n] : off_[n]; };

  // Conv ring offsets for this slot.
  const uint64_t convSlotFloats = (c.convKernel - 1) * (2ull * kvDim + 2ull * H);
  const uint64_t convSlotBytes = (convSlotFloats * 4 + 255) & ~uint64_t(255);
  const uint64_t slotOff = uint64_t(slot) * convSlotBytes;
  const uint64_t stBase = state_.address + slotOff;
  const uint64_t ringK = stBase;
  const uint64_t ringV = ringK + (c.convKernel - 1) * kvDim * 4;
  const uint64_t ringAo = ringV + (c.convKernel - 1) * kvDim * 4;
  const uint64_t ringFo = ringAo + (c.convKernel - 1) * H * 4;
  const uint64_t specBase = verifyMode ? (specRingBase + slotOff) : 0ull;
  const uint64_t ringKOut = verifyMode ? specBase : 0ull;
  const uint64_t ringVOut = verifyMode ? (specBase + (ringV - ringK)) : 0ull;
  const uint64_t ringAoOut = verifyMode ? (specBase + (ringAo - ringK)) : 0ull;
  const uint64_t ringFoOut = verifyMode ? (specBase + (ringFo - ringK)) : 0ull;

  const bool isSwa = c.isSwa[phys];
  const uint64_t rowBytes = uint64_t(T) * H * 4;

  // 1. AttnRes mixing for attention Q/K/V inputs.
  uint64_t qIn = xAddr, kIn = xAddr, vIn = xAddr;
  if (phys > 0) {
    uint32_t Q = isSwa ? 1u : 3u;
    MixPush mp{};
    for (std::size_t b = 0; b < blocks.size(); ++b) mp.states[b] = blocks[b];
    mp.states[blocks.size()] = xAddr;
    mp.queries = addr(bp + "attn_res_query.weight");
    mp.out_ = S("mix_out");
    mp.M = uint32_t(blocks.size() + 1);
    mp.Q = Q;
    mp.H = H;
    mp.eps = c.eps;
    gpu_.dispatch(pipe_[Q == 1u ? "inkling_mix_1" : Q == 3u ? "inkling_mix_3" : "inkling_mix"], mp, T);
    gpu_.barrier();
    qIn = S("mix_out");
    kIn = isSwa ? S("mix_out") : (S("mix_out") + rowBytes);
    vIn = isSwa ? S("mix_out") : (S("mix_out") + 2 * rowBytes);
  }
  stamp("mix");

  // 2. Optional loop control on attention inputs.
  if (msgAddr != 0) {
    const char *cnames[3] = {"q", "k", "v"};
    const char *dsts[3] = {"ctrl_q", "ctrl_k", "ctrl_v"};
    uint64_t srcs[3] = {qIn, kIn, vIn};
    if (!batchMode) {
      uint64_t cInStride = uint64_t(2) * H * 4u;
      uint64_t cHStride = uint64_t(std::max<uint32_t>(128u, c.loopGateRank)) * 4u;
      for (uint32_t j = 0; j < 3; ++j)
        gpu_.dispatch(pipe_["inkling_ctrl_prep"],
                      CtrlPrepPush{srcs[j], msgAddr, S("ctrl_in") + j * cInStride, H, j, 4u, c.eps}, 1);
      gpu_.barrier();
      for (uint32_t j = 0; j < 3; ++j)
        inkling_dense_proj(bp + "loop_" + cnames[j] + "_ctrl_down.weight", S("ctrl_in") + j * cInStride, 1,
                           S("ctrl_h") + j * cHStride, false, 2 * H, c.loopGateRank, false);
      gpu_.barrier();
      for (uint32_t j = 0; j < 3; ++j)
        gpu_.dispatch(pipe_["inkling_ctrl_apply"],
                      CtrlApplyPush{S("ctrl_h") + j * cHStride, addr(bp + "loop_" + cnames[j] + "_ctrl_gain.weight"),
                                    addr(bp + "loop_" + cnames[j] + "_ctrl_forget.weight"),
                                    srcs[j], msgAddr, S(dsts[j]), H, c.loopGateRank, j, 4u},
                      (H + 15) / 16, 1);
      gpu_.barrier();
    } else {
      for (uint32_t j = 0; j < 3; ++j) {
        CtrlPrepPush cp{srcs[j], msgAddr, S("ctrl_in"), H, j, 4u, c.eps};
        gpu_.dispatch(pipe_["inkling_ctrl_prep"], cp, T);
        gpu_.barrier();
        inkling_dense_proj(bp + "loop_" + cnames[j] + "_ctrl_down.weight", S("ctrl_in"), T,
                           S("ctrl_h"), batchMode, 2 * H, c.loopGateRank, false);
        gpu_.barrier();
        if (T >= 16) {
          CtrlGemmPush cg{S("ctrl_h"), addr(bp + "loop_" + cnames[j] + "_ctrl_gain.weight"),
                          addr(bp + "loop_" + cnames[j] + "_ctrl_forget.weight"),
                          srcs[j], msgAddr, S(dsts[j]), H, c.loopGateRank, j, T};
          gpu_.dispatch(pipe_["inkling_ctrl_gemm"], cg, (H + 63) / 64, (T + 31) / 32);
        } else {
          CtrlApplyPush ca{S("ctrl_h"), addr(bp + "loop_" + cnames[j] + "_ctrl_gain.weight"),
                           addr(bp + "loop_" + cnames[j] + "_ctrl_forget.weight"),
                           srcs[j], msgAddr, S(dsts[j]), H, c.loopGateRank, j, 4u};
          gpu_.dispatch(pipe_["inkling_ctrl_apply"], ca, (H + 15) / 16, T);
        }
        gpu_.barrier();
      }
    }
    qIn = S("ctrl_q");
    kIn = S("ctrl_k");
    vIn = S("ctrl_v");
  }
  stamp("ctrl");

  // 3. Attention input RMSNorms.
  uint64_t qNormIn = S("ctrl_q"), kNormIn = S("ctrl_k"), vNormIn = S("ctrl_v");
  if (isSwa) {
    if (msgAddr != 0) {
      qNormIn = S("xn");
      kNormIn = S("tmp");
      vNormIn = S("mix_out");
      gpu_.dispatch(pipe_["rmsnorm_f32"], NormPush{qIn, addr(bp + "attn_norm.weight"), qNormIn, 0, H, 0u, c.eps}, T);
      gpu_.dispatch(pipe_["rmsnorm_f32"], NormPush{kIn, addr(bp + "attn_norm.weight"), kNormIn, 0, H, 0u, c.eps}, T);
      gpu_.dispatch(pipe_["rmsnorm_f32"], NormPush{vIn, addr(bp + "attn_norm.weight"), vNormIn, 0, H, 0u, c.eps}, T);
    } else {
      qNormIn = kNormIn = vNormIn = S("xn");
      gpu_.dispatch(pipe_["rmsnorm_f32"], NormPush{qIn, addr(bp + "attn_norm.weight"), qNormIn, 0, H, 0u, c.eps}, T);
    }
  } else {
    qNormIn = S("xn");
    kNormIn = S("tmp");
    vNormIn = S("bank_out"); // safe scratch only when not needed? NO, bank_out holds loop bank! Use ctrl_q/k/v!
    if (msgAddr != 0) {
      // srcs already in ctrl_q/k/v; normalize into xn, tmp, mix_out
      vNormIn = S("mix_out");
    } else {
      vNormIn = S("ctrl_v");
    }
    gpu_.dispatch(pipe_["rmsnorm_f32"], NormPush{qIn, addr(bp + "attn_q_inp_norm.weight"), qNormIn, 0, H, 0u, c.eps}, T);
    gpu_.dispatch(pipe_["rmsnorm_f32"], NormPush{kIn, addr(bp + "attn_k_inp_norm.weight"), kNormIn, 0, H, 0u, c.eps}, T);
    gpu_.dispatch(pipe_["rmsnorm_f32"], NormPush{vIn, addr(bp + "attn_v_inp_norm.weight"), vNormIn, 0, H, 0u, c.eps}, T);
  }
  gpu_.barrier();
  stamp("norm");

  // 4. Q, K, V, Gate, Rel projections + dynamic conv taps + sinks.
  auto rec_i8_verify_quant = [&](const sq::Weight &lw, uint64_t in, uint32_t slotBase) {
    const uint64_t signs = lw.rotated ? addr(lw.signs) : 0;
    for (uint32_t s = 0; s < lw.segments.size(); ++s) {
      uint64_t dst = S("recd") + uint64_t(slotBase + s) * MaxVerify * Rec;
      gpu_.dispatch(quant_pipe(uint32_t(lw.k)),
                    QuantPush{in, signs, addr(lw.inputScale), 0, 0, 0, dst,
                              uint32_t(lw.k), uint32_t(lw.k), lw.segments[s].scaleIndex, 0, Rec},
                    T);
    }
  };
  auto rec_i8_verify_gemv = [&](const sq::Weight &lw, uint64_t out, uint32_t slotBase) {
    const auto &pipe = pipe_.at("gemv_i8_b" + std::to_string(T));
    for (uint32_t s = 0; s < lw.segments.size(); ++s) {
      const auto &seg = lw.segments[s];
      uint32_t rows = uint32_t(seg.end - seg.begin);
      uint64_t a8 = S("recd") + uint64_t(slotBase + s) * MaxVerify * Rec;
      GemvI8BPush gp{addr(lw.core) + seg.begin * lw.k, a8, addr(lw.outputScale) + seg.begin * 2,
                     out + seg.begin * 4, uint32_t(lw.k), rows, Rec, uint32_t(lw.n)};
      gpu_.dispatch(pipe, gp, (rows + 3) / 4);
    }
  };

  if (!batchMode || verifyMode) {
    struct Lin { std::string w; uint64_t in, out; };
    Lin lins[5] = {
        {tp + "attention.q", qNormIn, S("q_in")},
        {tp + "attention.k", kNormIn, S("k_in")},
        {tp + "attention.v", vNormIn, S("v_in")},
        {tp + "attention.gate", qNormIn, S("g_in")},
        {tp + "attention.rel", qNormIn, S("r_in")},
    };
    uint32_t slotBase = 0;
    for (auto &li : lins) {
      const sq::Weight &lw = ck_.weight(li.w);
      if (verifyMode) rec_i8_verify_quant(lw, li.in, slotBase);
      else record_linear_quant(lw, li.in, slotBase);
      slotBase += uint32_t(lw.segments.size());
    }
    inkling_dense_proj(bp + "attn_sink_proj.weight", qNormIn, T, S("sinks"), false, H, c.heads, false);
    if (!isSwa) {
      inkling_dense_proj(bp + "attn_k_conv_proj.weight", kNormIn, T, S("kdyn"), false, H,
                         c.kvHeads * c.convKernel, false);
      inkling_dense_proj(bp + "attn_v_conv_proj.weight", vNormIn, T, S("vdyn"), false, H,
                         c.kvHeads * c.convKernel, false);
    }
    gpu_.barrier();
    slotBase = 0;
    for (auto &li : lins) {
      const sq::Weight &lw = ck_.weight(li.w);
      if (verifyMode) rec_i8_verify_gemv(lw, li.out, slotBase);
      else record_linear_gemv(lw, li.out, slotBase);
      slotBase += uint32_t(lw.segments.size());
    }
  } else {
    inkling_quant_linear(tp + "attention.q", qNormIn, T, S("q_in"), batchMode);
    inkling_quant_linear(tp + "attention.k", kNormIn, T, S("k_in"), batchMode);
    inkling_quant_linear(tp + "attention.v", vNormIn, T, S("v_in"), batchMode);
    inkling_quant_linear(tp + "attention.gate", qNormIn, T, S("g_in"), batchMode);
    inkling_quant_linear(tp + "attention.rel", qNormIn, T, S("r_in"), batchMode);
    inkling_dense_proj(bp + "attn_sink_proj.weight", qNormIn, T, S("sinks"), batchMode, H, c.heads, false);
    if (!isSwa) {
      inkling_dense_proj(bp + "attn_k_conv_proj.weight", kNormIn, T, S("kdyn"), batchMode, H,
                         c.kvHeads * c.convKernel, false);
      inkling_dense_proj(bp + "attn_v_conv_proj.weight", vNormIn, T, S("vdyn"), batchMode, H,
                         c.kvHeads * c.convKernel, false);
    }
  }
  gpu_.barrier();
  stamp("attn.in");

  // 5. K/V ShortConv.
  float kvInvDen = 1.0f / std::sqrt(float((isSwa ? 1 : 2) * c.convKernel + 1));
  if (batchMode && T > 1) {
    gpu_.dispatch(pipe_["inkling_sconv_b"],
                  SconvPush{S("k_in"), addr(bp + "attn_k_conv.weight"), ringK, isSwa ? 0 : S("kdyn"), 0,
                            S("kconv"), kvDim, T, kvDim, isSwa ? 0u : c.kvHeads, kvInvDen},
                  kvDim / 128, (T + 31) / 32);
    gpu_.dispatch(pipe_["inkling_sconv_b"],
                  SconvPush{S("v_in"), addr(bp + "attn_v_conv.weight"), ringV, isSwa ? 0 : S("vdyn"), 0,
                            S("vconv"), kvDim, T, kvDim, isSwa ? 0u : c.kvHeads, kvInvDen},
                  kvDim / 128, (T + 31) / 32);
    gpu_.barrier();
    gpu_.dispatch(pipe_["inkling_sconv_save"], SconvSavePush{S("k_in"), ringK, ringKOut, kvDim, T, kvDim, uint32_t(specRingStride)}, kvDim / 128);
    gpu_.dispatch(pipe_["inkling_sconv_save"], SconvSavePush{S("v_in"), ringV, ringVOut, kvDim, T, kvDim, uint32_t(specRingStride)}, kvDim / 128);
    gpu_.barrier();
  } else {
    gpu_.dispatch(pipe_["inkling_sconv"],
                  SconvPush{S("k_in"), addr(bp + "attn_k_conv.weight"), ringK, isSwa ? 0 : S("kdyn"), 0,
                            S("kconv"), kvDim, T, kvDim, isSwa ? 0u : c.kvHeads, kvInvDen},
                  kvDim / 128);
    gpu_.dispatch(pipe_["inkling_sconv"],
                  SconvPush{S("v_in"), addr(bp + "attn_v_conv.weight"), ringV, isSwa ? 0 : S("vdyn"), 0,
                            S("vconv"), kvDim, T, kvDim, isSwa ? 0u : c.kvHeads, kvInvDen},
                  kvDim / 128);
    gpu_.barrier();
  }

  // 6. Attention prep (clip Q, K, R, RMSNorm V, apply tau on full-attn, store KV cache).
  uint64_t kvLayerBytes = uint64_t(c.kvHeads) * opt_.capacity * kvElemBytes_;
  uint64_t kc = kv_.address + uint64_t(slot) * 2 * kvLayerBytes;
  uint64_t vc = kc + kvLayerBytes;
  const bool useFa = batchMode && T >= 2 && !std::getenv("ENGINE_SPLITK_ATTN");
  InkAttnPrepPush ap{
      S("q_in"), S("kconv"), S("vconv"), S("r_in"), addr(bp + "attn_q_clip.weight"),
      addr(bp + "attn_rel_clip.weight"), S("q"), S("r"), kc, vc,
      c.heads, c.kvHeads, c.headDim, c.dRel, pos0, opt_.capacity, qDim, kvDim, kvDim, rDim,
      isSwa ? 0u : 1u, c.logScaleFloor, c.eps, c.qkClip, c.relClip, c.logScaleAlpha};
  gpu_.dispatch(pipe_[useFa ? "inkling_attn_prep_h" : "inkling_attn_prep"], ap, 2 * c.heads + 2 * c.kvHeads, T);
  gpu_.barrier();
  stamp("attn.prep");

  // 7. Attention + sigmoid gate.
  uint32_t extent = isSwa ? c.swaWindow : c.relExtent;
  uint64_t relBiasAddr = addr(bp + "attn_rel_bias.weight");
  if (useFa) {
    InkAttnFaPush fp{S("q"), S("r"), S("sinks"), relBiasAddr, kc, vc, S("g_in"), S("attn_o"),
                     c.heads, c.kvHeads, pos0, opt_.capacity, T, isSwa ? c.swaWindow : 0u, extent, 0u};
    gpu_.dispatch(pipe_["inkling_attn_fa"], fp, (T + 31u) / 32u, c.kvHeads);
    gpu_.barrier();
  } else {
    uint32_t pStartMin = (isSwa && pos0 + 1u > c.swaWindow) ? (pos0 + 1u - c.swaWindow) : 0u;
    uint32_t chunk0 = pStartMin / AttnChunk;
    for (uint32_t t0 = 0; t0 < T; t0 += AttnGroup) {
      uint32_t nt = std::min(AttnGroup, T - t0);
      uint32_t lastPos = pos0 + t0 + nt - 1u;
      uint32_t chunks = (lastPos / AttnChunk + 1u) - chunk0;
      InkAttnPush atp{
          S("q") + uint64_t(t0) * qDim * 4, S("r") + uint64_t(t0) * rDim * 4,
          S("sinks") + uint64_t(t0) * c.heads * 4, relBiasAddr, kc, vc, S("part"),
          c.heads, c.kvHeads, pos0 + t0, opt_.capacity, chunks, isSwa ? c.swaWindow : 0u, extent, chunk0};
      gpu_.dispatch(pipe_["inkling_attn"], atp, c.kvHeads, chunks, nt);
      gpu_.barrier();
      InkAttnMergePush mgp{S("part"), S("g_in") + uint64_t(t0) * qDim * 4,
                           S("attn_o") + uint64_t(t0) * qDim * 4, chunks, c.heads, c.headDim};
      gpu_.dispatch(pipe_["inkling_attn_merge"], mgp, c.heads, nt);
      gpu_.barrier();
    }
  }
  stamp("attn.core");

  // 8. Attention output projection + post-conv (+ residual / block push).
  if (verifyMode) {
    const sq::Weight &ow = ck_.weight(tp + "attention.output");
    rec_i8_verify_quant(ow, S("attn_o"), 0);
    gpu_.barrier();
    rec_i8_verify_gemv(ow, S("tmp"), 0);
  } else {
    inkling_quant_linear(tp + "attention.output", S("attn_o"), T, S("tmp"), batchMode);
  }
  gpu_.barrier();
  stamp("attn.out");

  bool newBlock = (phys % c.attnResBlock == 0);
  if (newBlock) {
    const char *bname[4] = {"blk0", "blk1", "blk2", "blk3"};
    uint32_t bidx = phys / c.attnResBlock;
    if (bidx >= 4) throw sq::Error("more than 4 attn_res blocks");
    gpu_.copy(buf, bufOff(batchMode ? "x" : "x"), buf, bufOff(bname[bidx]), rowBytes);
    gpu_.barrier();
    blocks.push_back(S(bname[bidx]));
  }
  float staticInvDen = 1.0f / std::sqrt(float(c.convKernel + 1));
  if (batchMode && T > 1) {
    gpu_.dispatch(pipe_["inkling_sconv_b"],
                  SconvPush{S("tmp"), addr(bp + "attn_post_conv.weight"), ringAo, 0,
                            newBlock ? 0 : xAddr, xAddr, H, T, H, 0u, staticInvDen},
                  H / 128, (T + 31) / 32);
    gpu_.barrier();
    gpu_.dispatch(pipe_["inkling_sconv_save"], SconvSavePush{S("tmp"), ringAo, ringAoOut, H, T, H, uint32_t(specRingStride)}, H / 128);
    gpu_.barrier();
  } else {
    gpu_.dispatch(pipe_["inkling_sconv"],
                  SconvPush{S("tmp"), addr(bp + "attn_post_conv.weight"), ringAo, 0,
                            newBlock ? 0 : xAddr, xAddr, H, T, H, 0u, staticInvDen},
                  H / 128);
    gpu_.barrier();
  }

  // 9. FFN mixing + optional loop control + ffn_norm.
  {
    MixPush mp{};
    for (std::size_t b = 0; b < blocks.size(); ++b) mp.states[b] = blocks[b];
    mp.states[blocks.size()] = xAddr;
    mp.queries = addr(bp + "ffn_res_query.weight");
    mp.out_ = S("xn");
    mp.M = uint32_t(blocks.size() + 1);
    mp.Q = 1u;
    mp.H = H;
    mp.eps = c.eps;
    gpu_.dispatch(pipe_["inkling_mix_1"], mp, T);
    gpu_.barrier();
  }
  stamp("mix");
  uint64_t ffnIn = S("xn");
  if (msgAddr != 0) {
    CtrlPrepPush cp{ffnIn, msgAddr, S("ctrl_in"), H, 3u, 4u, c.eps};
    gpu_.dispatch(pipe_["inkling_ctrl_prep"], cp, T);
    gpu_.barrier();
    inkling_dense_proj(bp + "loop_ffn_ctrl_down.weight", S("ctrl_in"), T,
                       S("ctrl_h"), batchMode, 2 * H, c.loopGateRank, false);
    gpu_.barrier();
    if (batchMode && T >= 16) {
      CtrlGemmPush cg{S("ctrl_h"), addr(bp + "loop_ffn_ctrl_gain.weight"),
                      addr(bp + "loop_ffn_ctrl_forget.weight"),
                      ffnIn, msgAddr, S("tmp"), H, c.loopGateRank, 3u, T};
      gpu_.dispatch(pipe_["inkling_ctrl_gemm"], cg, (H + 63) / 64, (T + 31) / 32);
    } else {
      CtrlApplyPush ca{S("ctrl_h"), addr(bp + "loop_ffn_ctrl_gain.weight"),
                       addr(bp + "loop_ffn_ctrl_forget.weight"),
                       ffnIn, msgAddr, S("tmp"), H, c.loopGateRank, 3u, 4u};
      gpu_.dispatch(pipe_["inkling_ctrl_apply"], ca, (H + 15) / 16, T);
    }
    gpu_.barrier();
    ffnIn = S("tmp");
  }
  stamp("ctrl");
  gpu_.dispatch(pipe_["rmsnorm_f32"], NormPush{ffnIn, addr(bp + "ffn_norm.weight"), S("xn"), 0, H, 0u, c.eps}, T);
  gpu_.barrier();
  stamp("norm");

  // 10. Router + topK.
  inkling_dense_proj(bp + "ffn_gate_inp.weight", S("xn"), T, S("rlog"), batchMode, H, c.experts, true);
  gpu_.barrier();
  gpu_.dispatch(pipe_["inkling_topk"],
                InkTopkPush{S("rlog"), addr(bp + "exp_probs_b.bias"), S("sel"), S("wts"),
                            c.experts, E, c.routeScale},
                T);
  gpu_.barrier();
  stamp("router");

  // 11. Routed MoE experts (SHI4 H128 + fused SiTU).
  const sq::Weight &gw = ck_.weight(tp + "moe.experts.0.gate");
  const sq::Weight &dw = ck_.weight(tp + "moe.experts.0.down");
  if (!batchMode) {
    auto inkling_expert_gemv = [&](const sq::Weight &w, uint64_t a8, uint64_t out, uint32_t outStride) {
      const uint32_t rows = uint32_t(w.n / c.experts);
      uint32_t lanes = 32u;
      if ((w.k / 32u) % 8u == 0u && (w.k / 32u) % 32u != 0u) lanes = 8u;
      else if ((w.k / 32u) % 4u == 0u && (w.k / 32u) % 16u != 0u) lanes = 4u;
      GemvShi4Push p{addr(w.core), addr(w.corrections), a8, addr(w.outputScale), out, S("sel"),
                     uint32_t(w.k), rows, Rec, outStride};
      gpu_.dispatch(pipe_["shi4_" + std::to_string(lanes)], p, rows / (4u * 32u / lanes), E);
    };
    record_quant(S("xn"), addr(gw.signs), addr(gw.inputScale), S("sel"), H, 0, 0, 0, E, scale_map(gw));
    gpu_.barrier();
    stamp("moe.quant1");
    inkling_expert_gemv(gw, S("a8"), S("gu"), 2 * F);
    gpu_.barrier();
    stamp("moe.gateup");
    QuantPush q2{S("gu"), addr(dw.signs), addr(dw.inputScale), S("sel"), scale_map(dw), 0, S("a8"),
                 F, 2 * F, 0, 1, Rec, c.situBeta, c.situLinearBeta};
    gpu_.dispatch(pipe_["quant_situ_" + std::to_string(F)], q2, E);
    gpu_.barrier();
    stamp("moe.quant2");
    inkling_expert_gemv(dw, S("a8"), S("yd"), H);
    gpu_.barrier();
    stamp("moe.down");
    gpu_.dispatch(pipe_["inkling_moe_sum"], MoeSumPush{S("yd"), S("wts"), 0, S("tmp"), H, E}, (H / 4 + 255) / 256, 1);
  } else if (verifyMode) {
    gpu_.dispatch(pipe_["h128_rot_h"], H128Push{S("xn"), addr(gw.signs), S("xrot"), H}, T);
    GroupSmallPush gr{S("sel"), S("cnt"), S("off"), S("rtok"), S("rexp"), S("pos"), S("actExp"), S("ind"),
                      T, E, c.experts, (2 * F) / 16u, H / 32u};
    gpu_.dispatch(pipe_["group_small"], gr, 1);
    gpu_.barrier();
    QuantPush q1{S("xrot"), 0, addr(gw.inputScale), S("rexp"), scale_map(gw), S("rtok"), S("rece"),
                 H, H, 0, 0, Rec};
    gpu_.dispatch(pipe_["quant_h_" + std::to_string(H)], q1, T * E);
    gpu_.barrier();
    stamp("moe.quant1");
    GemvShi4BPush gu{addr(gw.core), addr(gw.corrections), S("rece"), addr(gw.outputScale), S("gu"),
                     S("actExp"), S("cnt"), S("off"), H, 2 * F, Rec, 2 * F, T};
    gpu_.dispatch_indirect(pipe_["shi4_b8_h"], gu, buf, bufOff("ind"));
    gpu_.barrier();
    stamp("moe.gateup");
    QuantPush q2{S("gu"), addr(dw.signs), addr(dw.inputScale), S("rexp"), scale_map(dw), 0, S("rece"),
                 F, 2 * F, 0, 0, Rec, c.situBeta, c.situLinearBeta};
    gpu_.dispatch(pipe_["quant_situ_h_" + std::to_string(F)], q2, T * E);
    gpu_.barrier();
    stamp("moe.quant2");
    GemvShi4BPush dn{addr(dw.core), addr(dw.corrections), S("rece"), addr(dw.outputScale), S("yd"),
                     S("actExp"), S("cnt"), S("off"), F, H, Rec, H, T};
    gpu_.dispatch_indirect(pipe_["shi4_b4_h"], dn, buf, bufOff("ind") + 12);
    gpu_.barrier();
    stamp("moe.down");
    gpu_.dispatch(pipe_["inkling_moe_sum_h"], MoeSumPush{S("yd"), S("wts"), S("pos"), S("tmp"), H, E},
                  (H / 4 + 255) / 256, T);
  } else {
    gpu_.dispatch(pipe_["h128_rot_h"], H128Push{S("xn"), addr(gw.signs), S("xrot"), H}, T);
    const uint32_t moeTm = T >= 1536 ? 128u : 64u;
    GroupPush gr{S("sel"), S("cnt"), S("off"), S("rtok"), S("rexp"), S("pos"), S("ind"), S("tiles"),
                 T, E, c.experts, (2 * F + 127) / 128, (H + 127) / 128, moeTm};
    gpu_.dispatch(pipe_["group"], gr, 1);
    gpu_.barrier();
    QuantPush q1{S("xrot"), 0, addr(gw.inputScale), S("rexp"), scale_map(gw), S("rtok"), S("rece"),
                 H, H, 0, 0, Rec};
    gpu_.dispatch(pipe_["quant_h_" + std::to_string(H)], q1, T * E);
    gpu_.barrier();
    stamp("moe.quant1");
    GemmPush g1{addr(gw.core), S("rece"), addr(gw.outputScale), S("gu"), S("cnt"), S("off"),
                addr(gw.corrections), S("tiles"), H, 2 * F, 2 * F, 0, T, 2 * F, 0, 0, 0};
    gpu_.dispatch_indirect(pipe_[moeTm == 128 ? "gemm128_14_h" : "gemm14_32_h"], g1, batch_, boff_["ind"]);
    gpu_.barrier();
    stamp("moe.gateup");
    QuantPush q2{S("gu"), addr(dw.signs), addr(dw.inputScale), S("rexp"), scale_map(dw), 0, S("rece"),
                 F, 2 * F, 0, 0, Rec, c.situBeta, c.situLinearBeta};
    gpu_.dispatch(pipe_["quant_situ_h_" + std::to_string(F)], q2, T * E);
    gpu_.barrier();
    stamp("moe.quant2");
    GemmPush g2{addr(dw.core), S("rece"), addr(dw.outputScale), S("yd"), S("cnt"), S("off"),
                addr(dw.corrections), S("tiles"), F, H, H, 0, T, H, 0, 0, 0};
    gpu_.dispatch_indirect(pipe_[moeTm == 128 ? "gemm128_14_h" : "gemm14_32_h"], g2, batch_, boff_["ind"] + 12);
    gpu_.barrier();
    stamp("moe.down");
    gpu_.dispatch(pipe_["inkling_moe_sum_h"], MoeSumPush{S("yd"), S("wts"), S("pos"), S("tmp"), H, E},
                  (H / 4 + 255) / 256, T);
  }
  gpu_.barrier();

  // 12. FFN post-conv + residual add.
  if (batchMode && T > 1) {
    gpu_.dispatch(pipe_["inkling_sconv_b"],
                  SconvPush{S("tmp"), addr(bp + "ffn_post_conv.weight"), ringFo, 0,
                            xAddr, xAddr, H, T, H, 0u, staticInvDen},
                  H / 128, (T + 31) / 32);
    gpu_.barrier();
    gpu_.dispatch(pipe_["inkling_sconv_save"], SconvSavePush{S("tmp"), ringFo, ringFoOut, H, T, H, uint32_t(specRingStride)}, H / 128);
    gpu_.barrier();
  } else {
    gpu_.dispatch(pipe_["inkling_sconv"],
                  SconvPush{S("tmp"), addr(bp + "ffn_post_conv.weight"), ringFo, 0,
                            xAddr, xAddr, H, T, H, 0u, staticInvDen},
                  H / 128);
    gpu_.barrier();
  }
  stamp("combine");
}

void Model::inkling_head(uint64_t xAddr, const std::vector<uint64_t> &blocks, uint64_t outLogits,
                         const vk::Buffer *tapBuf, uint64_t tap48Off) {
  const auto &c = ck_.config();
  const uint32_t H = c.hidden;
  const uint64_t S = scratch_.address;
  auto R = [&](const char *n) { return S + off_[n]; };

  MixPush mp{};
  for (std::size_t b = 0; b < blocks.size(); ++b) mp.states[b] = blocks[b];
  mp.states[blocks.size()] = xAddr;
  mp.queries = addr("output_res_query.weight");
  mp.out_ = R("tmp");
  mp.M = uint32_t(blocks.size() + 1);
  mp.Q = 1u;
  mp.H = H;
  mp.eps = c.eps;
  gpu_.dispatch(pipe_["inkling_mix_1"], mp, 1);
  gpu_.barrier();
  gpu_.dispatch(pipe_["rmsnorm_f32"], NormPush{R("tmp"), addr("output_norm.weight"), R("xn"), 0, H, 0u, c.eps}, 1);
  gpu_.barrier();
  if (tapBuf != nullptr) {
    gpu_.copy(scratch_, off_["xn"], *tapBuf, tap48Off, uint64_t(H) * 4);
    gpu_.barrier();
  }

  const sq::Weight &hw = ck_.weight("lm_head");
  record_quant(R("xn"), 0, addr(hw.inputScale), 0, H, 0, 0, 0, 1);
  gpu_.barrier();
  uint32_t headRows = c.unpaddedVocab ? c.unpaddedVocab : c.vocab;
  GemvI8Push hd{addr(hw.core), R("a8"), addr(hw.outputScale), outLogits, 0, H, headRows, 0, 0};
  gpu_.dispatch(pipe_["gemv_i8"], hd, (headRows + 3) / 4);
  gpu_.barrier();
  if (c.logitSoftcap > 0.0f) {
    gpu_.dispatch(pipe_["inkling_softcap"], SoftcapPush{outLogits, headRows, c.logitSoftcap},
                  (headRows + 255) / 256);
  }
}

std::vector<float> Model::inkling_step(uint32_t token, int stopAfter) {
  const auto &c = ck_.config();
  if (pos_ >= opt_.capacity) throw sq::Error("context capacity exhausted");
  ensure_kv(pos_ + 1);
  const uint32_t H = c.hidden;
  std::vector<float> x(H);
  embed_token(token, x.data());
  std::memcpy(io_.map, x.data(), H * 4);

  const uint64_t S = scratch_.address;
  auto R = [&](const char *n) { return S + off_[n]; };
  stamps_.clear();
  gpu_.begin();
  stamp("start");
  gpu_.copy(io_, 0, scratch_, off_["tmp"], H * 4);
  gpu_.barrier();
  gpu_.dispatch(pipe_["rmsnorm_f32"], NormPush{R("tmp"), addr("token_embd_norm.weight"), R("x"), 0, H, 0u, c.eps}, 1);
  gpu_.barrier();

  const uint32_t totalVisits = c.layers + (c.loopPasses - 1) * (c.loopEnd - c.loopStart);
  const uint32_t lastVisit = stopAfter >= 0 ? uint32_t(stopAfter) : (totalVisits - 1);
  const uint64_t traceOff = ioLogitsOff_ + uint64_t(c.vocab) * 4;
  std::vector<uint64_t> blocks;
  uint32_t visit = 0;
  auto record_trace = [&]() {
    if (dspark_ && (visit == 5u || visit == 23u || visit == 41u)) {
      uint32_t slotIdx = (visit == 5u) ? 0u : (visit == 23u) ? 1u : 2u;
      gpu_.copy(scratch_, off_["x"], dspark_->step_taps_buf(), uint64_t(slotIdx) * H * 4, H * 4);
      gpu_.barrier();
    }
    if (opt_.trace)
      gpu_.copy(scratch_, off_["x"], io_, traceOff + uint64_t(visit) * H * 4, H * 4);
    ++visit;
  };
  auto capture_pre_visit = [&](uint32_t v) {
    if (dspark_ && (v == 5u || v == 23u || v == 41u)) {
      uint32_t slotIdx = (v == 5u) ? 0u : (v == 23u) ? 1u : 2u;
      gpu_.copy(scratch_, off_["x"], dspark_->step_taps_buf(), uint64_t(slotIdx) * H * 4, H * 4);
      gpu_.barrier();
    }
  };

  for (uint32_t il = 0; il < c.loopStart && visit <= lastVisit; ++il) {
    capture_pre_visit(visit);
    inkling_layer(il, il, 1, pos_, R("x"), blocks, 0, false);
    record_trace();
  }

  std::vector<uint64_t> preludeBlocks = blocks;
  if (visit <= lastVisit) {
    gpu_.copy(scratch_, off_["x"], scratch_, off_["prelude"], H * 4);
    gpu_.barrier();
  }
  for (uint32_t ps = 0; ps < c.loopPasses && visit <= lastVisit; ++ps) {
    if (ps > 0) {
      gpu_.copy(scratch_, off_["x"], scratch_, off_["bank_out"], H * 4);
      gpu_.copy(scratch_, off_["blk2"], scratch_, off_["bank2"], H * 4);
      gpu_.copy(scratch_, off_["prelude"], scratch_, off_["x"], H * 4);
      gpu_.barrier();
      blocks = preludeBlocks;
    }
    for (uint32_t ip = c.loopStart; ip < c.loopEnd && visit <= lastVisit; ++ip) {
      uint32_t slot = (ps == 0) ? ip : (c.layers + (ps - 1) * (c.loopEnd - c.loopStart) + (ip - c.loopStart));
      uint64_t msgAddr = 0;
      if (ps > 0) {
        MixPush mp{};
        mp.states[0] = R("bank2");
        mp.states[1] = R("bank_out");
        mp.queries = addr(BT(ip) + "loop_msg_query.weight");
        mp.out_ = R("mix_out");
        mp.M = 2u;
        mp.Q = 4u;
        mp.H = H;
        mp.eps = c.eps;
        gpu_.dispatch(pipe_["inkling_mix_4"], mp, 1);
        gpu_.barrier();
        // Store loop messages in prelude-safe dedicated? Copy mix_out -> act? Wait: mix_out is reused by attn_res_query!
        // Use scratch off_["rlog"]? No, use a dedicated copy? Wait: we only need msgAddr valid during inkling_layer!
        // Look: attn_res_query overwrites mix_out! So copy mix_out (4*H*4) into gu (which isn't used until step 11, AFTER step 9 ffn ctrl!).
        // Wait: step 9 ffn ctrl runs BEFORE step 11 MoE! So gu is 100% free during steps 1..9!
        gpu_.copy(scratch_, off_["mix_out"], scratch_, off_["gu"], 4 * H * 4);
        gpu_.barrier();
        msgAddr = R("gu");
      }
      stamp("mix");
      capture_pre_visit(visit);
      inkling_layer(slot, ip, 1, pos_, R("x"), blocks, msgAddr, false);
      record_trace();
    }
  }
  for (uint32_t il = c.loopEnd; il < c.layers && visit <= lastVisit; ++il) {
    capture_pre_visit(visit);
    inkling_layer(il, il, 1, pos_, R("x"), blocks, 0, false);
    record_trace();
  }

  if (stopAfter >= 0) {
    gpu_.copy(scratch_, off_["x"], io_, 0, H * 4);
  } else {
    inkling_head(R("x"), blocks, io_.address + ioLogitsOff_,
                 dspark_ ? &dspark_->step_taps_buf() : nullptr, 3ull * H * 4);
    stamp("head");
    if (dspark_) {
      dspark_->store_context_kv(1, pos_, dspark_->step_taps_buf(), 0, H, false);
      stamp("dspark.ctx");
    }
  }
  gpu_.host_barrier();
  gpu_.submit_wait();
  ++pos_;

  if (opt_.timing) {
    auto ts = gpu_.read_ts(uint32_t(stamps_.size()));
    timing_.clear();
    for (std::size_t k = 1; k < stamps_.size(); ++k) timing_[stamps_[k]] += (ts[k] - ts[k - 1]) / 1e6;
    timing_["total"] = ts.back() / 1e6;
  }
  if (opt_.trace) {
    trace_.resize(uint64_t(lastVisit + 1) * H);
    std::memcpy(trace_.data(), static_cast<const char *>(io_.map) + traceOff, trace_.size() * 4);
  }
  if (stopAfter >= 0) {
    std::vector<float> out(H);
    std::memcpy(out.data(), io_.map, H * 4);
    return out;
  }
  std::vector<float> logits(c.vocab, -1e30f);
  uint32_t headRows = c.unpaddedVocab ? c.unpaddedVocab : c.vocab;
  std::memcpy(logits.data(), static_cast<const char *>(io_.map) + ioLogitsOff_, uint64_t(headRows) * 4);
  lastLogits_ = logits;
  return logits;
}

void Model::inkling_prefill(const std::vector<uint32_t> &ids) {
  const auto &c = ck_.config();
  const uint32_t H = c.hidden;
  if (pos_ + ids.size() > opt_.capacity) throw sq::Error("context capacity exhausted");
  ensure_kv(pos_ + uint32_t(ids.size()));
  if (ids.size() == 1 || std::getenv("ENGINE_SERIAL_PREFILL")) {
    for (std::size_t i = 0; i < ids.size(); ++i) inkling_step(ids[i], -1);
    return;
  }

  timing_.clear();
  stamps_.clear();
  for (std::size_t s = 0; s < ids.size(); s += opt_.chunk) {
    uint32_t Tn = uint32_t(std::min<std::size_t>(opt_.chunk, ids.size() - s));
    float *x = reinterpret_cast<float *>(static_cast<char *>(io_.map) + ioEmbedOff_);
    for (uint32_t t = 0; t < Tn; ++t) embed_token(ids[s + t], x + uint64_t(t) * H);

    bool last = s + Tn == ids.size();
    const uint64_t BA = batch_.address;
    auto B = [&](const char *n) { return BA + boff_[n]; };
    std::vector<uint64_t> blocks, preludeBlocks;

    gpu_.begin();
    stamp("start");
    gpu_.copy(io_, ioEmbedOff_, batch_, boff_["tmp"], uint64_t(Tn) * H * 4);
    gpu_.barrier();
    gpu_.dispatch(pipe_["rmsnorm_f32"], NormPush{B("tmp"), addr("token_embd_norm.weight"), B("x"), 0, H, 0u, c.eps}, Tn);
    gpu_.barrier();

    uint32_t subCount = 0;
    auto maybe_flush = [&](bool forceEnd) {
      ++subCount;
      if (!forceEnd && (subCount % opt_.layersPerSubmit == 0)) {
        gpu_.submit_wait();
        collect_timing();
        gpu_.begin();
        stamp("start");
      }
    };

    const uint64_t traceOff = ioLogitsOff_ + uint64_t(c.vocab) * 4;
    uint32_t visit = 0;
    const uint64_t prefillTapStride = uint64_t(std::max<uint32_t>(opt_.chunk, 8u)) * H;
    auto capture_prefill_tap = [&](uint32_t v) {
      if (dspark_ && (v == 5u || v == 23u || v == 41u)) {
        uint32_t slotIdx = (v == 5u) ? 0u : (v == 23u) ? 1u : 2u;
        gpu_.copy(batch_, boff_["x"], dspark_->prefill_taps_buf(),
                  uint64_t(slotIdx) * prefillTapStride * 4, uint64_t(Tn) * H * 4);
        gpu_.barrier();
      }
    };
    auto record_prefill_trace = [&]() {
      if (last && opt_.trace)
        gpu_.copy(batch_, boff_["x"] + uint64_t(Tn - 1) * H * 4, io_, traceOff + uint64_t(visit) * H * 4, H * 4);
      ++visit;
    };

    for (uint32_t il = 0; il < c.loopStart; ++il) {
      capture_prefill_tap(visit);
      inkling_layer(il, il, Tn, pos_, B("x"), blocks, 0, true);
      record_prefill_trace();
      maybe_flush(false);
    }
    preludeBlocks = blocks;
    gpu_.copy(batch_, boff_["x"], batch_, boff_["prelude"], uint64_t(Tn) * H * 4);
    gpu_.barrier();

    for (uint32_t ps = 0; ps < c.loopPasses; ++ps) {
      if (ps > 0) {
        gpu_.copy(batch_, boff_["x"], batch_, boff_["bank_out"], uint64_t(Tn) * H * 4);
        gpu_.copy(batch_, boff_["blk2"], batch_, boff_["bank2"], uint64_t(Tn) * H * 4);
        gpu_.copy(batch_, boff_["prelude"], batch_, boff_["x"], uint64_t(Tn) * H * 4);
        gpu_.barrier();
        blocks = preludeBlocks;
      }
      for (uint32_t ip = c.loopStart; ip < c.loopEnd; ++ip) {
        uint32_t slot = (ps == 0) ? ip : (c.layers + (ps - 1) * (c.loopEnd - c.loopStart) + (ip - c.loopStart));
        uint64_t msgAddr = 0;
        if (ps > 0) {
          MixPush mp{};
          mp.states[0] = B("bank2");
          mp.states[1] = B("bank_out");
          mp.queries = addr(BT(ip) + "loop_msg_query.weight");
          mp.out_ = B("mix_out");
          mp.M = 2u;
          mp.Q = 4u;
          mp.H = H;
          mp.eps = c.eps;
          gpu_.dispatch(pipe_["inkling_mix_4"], mp, Tn);
          gpu_.barrier();
          gpu_.copy(batch_, boff_["mix_out"], batch_, boff_["gu"], 4 * uint64_t(Tn) * H * 4);
          gpu_.barrier();
          msgAddr = B("gu");
        }
        stamp("mix");
        capture_prefill_tap(visit);
        inkling_layer(slot, ip, Tn, pos_, B("x"), blocks, msgAddr, true);
        record_prefill_trace();
        maybe_flush(false);
      }
    }

    for (uint32_t il = c.loopEnd; il < c.layers; ++il) {
      capture_prefill_tap(visit);
      inkling_layer(il, il, Tn, pos_, B("x"), blocks, 0, true);
      record_prefill_trace();
      maybe_flush(il + 1 == c.layers);
    }

    if (dspark_) {
      MixPush mp{};
      for (std::size_t b = 0; b < blocks.size(); ++b) mp.states[b] = blocks[b];
      mp.states[blocks.size()] = B("x");
      mp.queries = addr("output_res_query.weight");
      mp.out_ = B("tmp");
      mp.M = uint32_t(blocks.size() + 1);
      mp.Q = 1u;
      mp.H = H;
      mp.eps = c.eps;
      gpu_.dispatch(pipe_["inkling_mix_1"], mp, Tn);
      gpu_.barrier();
      gpu_.dispatch(pipe_["rmsnorm_f32"],
                    NormPush{B("tmp"), addr("output_norm.weight"), B("xn"), 0, H, 0u, c.eps}, Tn);
      gpu_.barrier();
      gpu_.copy(batch_, boff_["xn"], dspark_->prefill_taps_buf(), 3ull * prefillTapStride * 4,
                uint64_t(Tn) * H * 4);
      gpu_.barrier();
      dspark_->store_context_kv(Tn, pos_, dspark_->prefill_taps_buf(), 0, prefillTapStride, false);
    }

    if (last) {
      gpu_.copy(batch_, boff_["x"] + uint64_t(Tn - 1) * H * 4, scratch_, off_["x"], H * 4);
      std::vector<uint64_t> lastBlocks;
      for (uint64_t baddr : blocks) {
        // Copy last token of each block into scratch blk0..blk3 so inkling_head works on scratch.
        uint32_t bi = uint32_t(lastBlocks.size());
        const char *bname[4] = {"blk0", "blk1", "blk2", "blk3"};
        gpu_.copy(batch_, (baddr - BA) + uint64_t(Tn - 1) * H * 4, scratch_, off_[bname[bi]], H * 4);
        lastBlocks.push_back(scratch_.address + off_[bname[bi]]);
      }
      gpu_.barrier();
      inkling_head(scratch_.address + off_["x"], lastBlocks, io_.address + ioLogitsOff_);
      stamp("head");
    }
    gpu_.host_barrier();
    gpu_.submit_wait();
    if (last && opt_.trace) {
      trace_.resize(uint64_t(visit) * H);
      std::memcpy(trace_.data(), static_cast<const char *>(io_.map) + traceOff, trace_.size() * 4);
    }
    collect_timing();
    pos_ += Tn;
  }

  lastLogits_.assign(c.vocab, -1e30f);
  uint32_t headRows = c.unpaddedVocab ? c.unpaddedVocab : c.vocab;
  std::memcpy(lastLogits_.data(), static_cast<const char *>(io_.map) + ioLogitsOff_, uint64_t(headRows) * 4);
}

void Model::inkling_head_batch(uint32_t T, uint64_t xAddr, const std::vector<uint64_t> &blocks,
                               uint64_t outLogits, uint64_t tap48Addr) {
  const auto &c = ck_.config();
  const uint32_t H = c.hidden;
  const uint64_t BA = batch_.address;
  auto B = [&](const char *n) { return BA + boff_[n]; };

  MixPush mp{};
  for (std::size_t b = 0; b < blocks.size(); ++b) mp.states[b] = blocks[b];
  mp.states[blocks.size()] = xAddr;
  mp.queries = addr("output_res_query.weight");
  mp.out_ = B("tmp");
  mp.M = uint32_t(blocks.size() + 1);
  mp.Q = 1u;
  mp.H = H;
  mp.eps = c.eps;
  gpu_.dispatch(pipe_["inkling_mix_1"], mp, T);
  gpu_.barrier();
  gpu_.dispatch(pipe_["rmsnorm_f32"], NormPush{B("tmp"), addr("output_norm.weight"), B("xn"), 0, H, 0u, c.eps}, T);
  gpu_.barrier();
  if (tap48Addr != 0ull)
    gpu_.copy(batch_, boff_["xn"], specTaps_, tap48Addr - specTaps_.address, uint64_t(T) * H * 4);

  const sq::Weight &hw = ck_.weight("lm_head");
  gpu_.dispatch(quant_pipe(H),
                QuantPush{B("xn"), 0, addr(hw.inputScale), 0, 0, 0, B("recd"), H, H, 0, 0, Rec}, T);
  gpu_.barrier();
  uint32_t headRows = c.unpaddedVocab ? c.unpaddedVocab : c.vocab;
  GemvI8BPush hd{addr(hw.core), B("recd"), addr(hw.outputScale), outLogits, H, headRows, Rec, c.vocab};
  gpu_.dispatch(pipe_.at("gemv_i8_b" + std::to_string(T)), hd, (headRows + 3) / 4);
  gpu_.barrier();
  if (c.logitSoftcap > 0.0f) {
    for (uint32_t t = 0; t < T; ++t)
      gpu_.dispatch(pipe_["inkling_softcap"],
                    SoftcapPush{outLogits + uint64_t(t) * c.vocab * 4, headRows, c.logitSoftcap},
                    (headRows + 255) / 256);
    gpu_.barrier();
  }
}

void Model::inkling_verify_forward(const std::vector<uint32_t> &tokens,
                                   std::vector<std::vector<float>> &outLogits) {
  const auto &c = ck_.config();
  const uint32_t Tn = uint32_t(tokens.size());
  if (Tn < 2 || Tn > max_verify())
    throw sq::Error("inkling_verify_forward: tokens.size() must be in [2, 8]");
  if (!mtpEnabled_)
    throw sq::Error("inkling_verify_forward requires MTP/DSpark buffers");
  if (pos_ + Tn > opt_.capacity)
    throw sq::Error("context capacity exhausted");
  ensure_kv(pos_ + Tn);

  const uint32_t H = c.hidden;
  float *xHost = reinterpret_cast<float *>(static_cast<char *>(io_.map) + ioEmbedOff_);
  for (uint32_t t = 0; t < Tn; ++t)
    embed_token(tokens[t], xHost + uint64_t(t) * H);

  const uint64_t BA = batch_.address;
  auto B = [&](const char *n) { return BA + boff_[n]; };
  std::vector<uint64_t> blocks, preludeBlocks;

  timing_.clear();
  stamps_.clear();
  gpu_.begin();
  stamp("start");
  gpu_.copy(io_, ioEmbedOff_, batch_, boff_["tmp"], uint64_t(Tn) * H * 4);
  gpu_.barrier();
  gpu_.dispatch(pipe_["rmsnorm_f32"], NormPush{B("tmp"), addr("token_embd_norm.weight"), B("x"), 0, H, 0u, c.eps}, Tn);
  gpu_.barrier();

  uint32_t visit = 0;
  auto maybe_tap = [&]() {
    int slotIdx = (visit == 5u) ? 0 : (visit == 23u) ? 1 : (visit == 41u) ? 2 : -1;
    if (slotIdx >= 0) {
      gpu_.copy(batch_, boff_["x"], specTaps_, uint64_t(slotIdx) * MaxVerify * H * 4, uint64_t(Tn) * H * 4);
      gpu_.barrier();
    }
    ++visit;
  };

  for (uint32_t il = 0; il < c.loopStart; ++il) {
    maybe_tap();
    inkling_layer(il, il, Tn, pos_, B("x"), blocks, 0, true, true, specState_.address, state_.size);
  }
  preludeBlocks = blocks;
  gpu_.copy(batch_, boff_["x"], batch_, boff_["prelude"], uint64_t(Tn) * H * 4);
  gpu_.barrier();

  for (uint32_t ps = 0; ps < c.loopPasses; ++ps) {
    if (ps > 0) {
      gpu_.copy(batch_, boff_["x"], batch_, boff_["bank_out"], uint64_t(Tn) * H * 4);
      gpu_.copy(batch_, boff_["blk2"], batch_, boff_["bank2"], uint64_t(Tn) * H * 4);
      gpu_.copy(batch_, boff_["prelude"], batch_, boff_["x"], uint64_t(Tn) * H * 4);
      gpu_.barrier();
      blocks = preludeBlocks;
    }
    for (uint32_t ip = c.loopStart; ip < c.loopEnd; ++ip) {
      uint32_t slot = (ps == 0) ? ip : (c.layers + (ps - 1) * (c.loopEnd - c.loopStart) + (ip - c.loopStart));
      maybe_tap();
      uint64_t msgAddr = 0;
      if (ps > 0) {
        MixPush mp{};
        mp.states[0] = B("bank2");
        mp.states[1] = B("bank_out");
        mp.queries = addr(BT(ip) + "loop_msg_query.weight");
        mp.out_ = B("mix_out");
        mp.M = 2u;
        mp.Q = 4u;
        mp.H = H;
        mp.eps = c.eps;
        gpu_.dispatch(pipe_["inkling_mix_4"], mp, Tn);
        gpu_.barrier();
        gpu_.copy(batch_, boff_["mix_out"], batch_, boff_["gu"], 4 * uint64_t(Tn) * H * 4);
        gpu_.barrier();
        msgAddr = B("gu");
      }
      stamp("mix");
      inkling_layer(slot, ip, Tn, pos_, B("x"), blocks, msgAddr, true, true, specState_.address, state_.size);
    }
  }

  for (uint32_t il = c.loopEnd; il < c.layers; ++il) {
    maybe_tap();
    inkling_layer(il, il, Tn, pos_, B("x"), blocks, 0, true, true, specState_.address, state_.size);
  }

  inkling_head_batch(Tn, B("x"), blocks, io_.address + ioLogitsOff_,
                     specTaps_.address + 3ull * MaxVerify * H * 4);
  stamp("head");
  gpu_.host_barrier();
  gpu_.submit_wait();
  collect_timing();

  lastVerifyT_ = Tn;
  outLogits.resize(Tn);
  uint32_t headRows = c.unpaddedVocab ? c.unpaddedVocab : c.vocab;
  const float *lgBase = reinterpret_cast<const float *>(static_cast<const char *>(io_.map) + ioLogitsOff_);
  for (uint32_t t = 0; t < Tn; ++t) {
    outLogits[t].assign(c.vocab, -1e30f);
    std::memcpy(outLogits[t].data(), lgBase + uint64_t(t) * c.vocab, uint64_t(headRows) * 4);
  }
}

void Model::inkling_verify_commit(const std::vector<uint32_t> &tokens, uint32_t keep,
                                  const std::vector<float> &finalLogits) {
  const uint32_t Tn = uint32_t(tokens.size());
  if (keep == 0 || keep > Tn || Tn != lastVerifyT_)
    throw sq::Error("inkling_verify_commit: bad keep count");
  gpu_.begin();
  gpu_.copy(specState_, uint64_t(keep - 1) * state_.size, state_, 0, state_.size);
  if (dspark_) {
    const uint32_t H = ck_.config().hidden;
    dspark_->store_context_kv(keep, pos_, specTaps_, 0, uint64_t(MaxVerify) * H, false);
  }
  gpu_.submit_wait();
  pos_ += keep;
  lastLogits_ = finalLogits;
}

std::vector<uint32_t> Model::dspark_draft_block(uint32_t anchorTok, uint32_t K,
                                                std::vector<std::vector<float>> *outLogits,
                                                bool adaptive) {
  if (!dspark_) throw sq::Error("dspark not initialized");
  const uint32_t H = ck_.config().hidden;
  std::vector<float> emb(H);
  embed_token(anchorTok, emb.data());
  return dspark_->draft_block(anchorTok, emb.data(), pos_, K, outLogits, adaptive);
}

std::map<std::string, double> Model::dspark_timing() const {
  return dspark_ ? dspark_->last_timing() : std::map<std::string, double>{};
}

} // namespace eng
