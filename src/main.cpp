// engine: run Qwen3.6-35B-A3B SQ4 on the GPU from token IDs.
//   engine --model M.gguf --ids 760,6511,314 [--gen N] [--logits FILE]
//          [--hidden LAYER FILE] [--timing] [--capacity N] [--spv DIR]
// Greedy continuation IDs go to stdout; per-token timing to stderr.
#include "model.hpp"
#include "serve.hpp"

#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>

static std::vector<uint32_t> parse_ids(const std::string &s) {
  std::vector<uint32_t> ids;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ','))
    if (!item.empty())
      ids.push_back(uint32_t(std::stoul(item)));
  return ids;
}

int main(int argc, char **argv) try {
  bool checkDecode = false;
  std::string model, spv, logitsFile, hiddenFile, traceFile, probeW, probeIn, probeOut;
  uint32_t probeE = 0;
  bool serve = false, prefillMode = false;
  std::string pplFile;
  uint32_t pplCtx = 512;
  int pplChunks = 0;
  std::string layersIn, layersOut, probeA4;
  std::vector<uint32_t> ids;
  int gen = 0, hiddenLayer = -1;
  eng::Options o;
  o.verbose = true;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
      return argv[++i];
    };
    if (a == "--model") model = next();
    else if (a == "--spv") spv = next();
    else if (a == "--ids") ids = parse_ids(next());
    else if (a == "--gen") gen = std::stoi(next());
    else if (a == "--logits") logitsFile = next();
    else if (a == "--hidden") { hiddenLayer = std::stoi(next()); hiddenFile = next(); }
    else if (a == "--probe") { probeW = next(); probeE = uint32_t(std::stoul(next())); probeIn = next(); probeOut = next(); }
    else if (a == "--layers") { layersIn = next(); layersOut = next(); }
    else if (a == "--serve") serve = true;
    else if (a == "--ppl") pplFile = next();
    else if (a == "--ppl-ctx") pplCtx = uint32_t(std::stoul(next()));
    else if (a == "--ppl-chunks") pplChunks = std::stoi(next());
    else if (a == "--a4") o.a4 = true;
    else if (a == "--probe-a4") { probeA4 = next(); probeIn = next(); probeOut = next(); }
    else if (a == "--a4-hsa") o.a4 = o.a4hsa = true;
    else if (a == "--timing") o.timing = true;
    else if (a == "--trace") { o.trace = true; traceFile = next(); }
    else if (a == "--capacity") o.capacity = uint32_t(std::stoul(next()));
    else if (a == "--chunk") o.chunk = uint32_t(std::stoul(next()));
    else if (a == "--layers-per-submit") o.layersPerSubmit = uint32_t(std::stoul(next()));
    else if (a == "--prefill") prefillMode = true;
    else if (a == "--check-decode") checkDecode = true;
    else throw std::runtime_error("unknown argument " + a);
  }
  if (!layersIn.empty()) {
    // Teacher forcing: IN holds [layers][H] residual inputs (ref x before
    // each layer); run each layer alone at position 0 on fresh state.
    if (spv.empty()) spv = (std::filesystem::path(argv[0]).parent_path() / "spv").string();
    eng::Model lm(model, spv, o);
    const uint32_t H = lm.config().hidden;
    std::ifstream in(layersIn, std::ios::binary);
    std::ofstream out(layersOut, std::ios::binary);
    for (uint32_t L = 0; L < lm.config().layers; ++L) {
      std::vector<float> x(H);
      in.read(reinterpret_cast<char *>(x.data()), std::streamsize(H * 4));
      lm.reset();
      std::vector<uint32_t> ex;
      auto y = lm.layer_once(L, x, &ex);
      out.write(reinterpret_cast<const char *>(y.data()), std::streamsize(H * 4));
      out.write(reinterpret_cast<const char *>(lm.lastMixer_.data()), std::streamsize(H * 4));
      std::fprintf(stderr, "layer %u experts", L);
      for (auto e : ex) std::fprintf(stderr, " %u", e);
      std::fprintf(stderr, "\n");
    }
    return 0;
  }
  if (!pplFile.empty()) {
    // Perplexity as llama-perplexity: chunks of pplCtx tokens, each from a
    // fresh state, scoring positions [ctx/2, ctx) (predicting tokens ctx/2+1..).
    if (spv.empty()) spv = (std::filesystem::path(argv[0]).parent_path() / "spv").string();
    std::ifstream in(pplFile, std::ios::binary | std::ios::ate);
    std::vector<uint32_t> toks(size_t(in.tellg()) / 4);
    in.seekg(0);
    in.read(reinterpret_cast<char *>(toks.data()), std::streamsize(toks.size() * 4));
    o.capacity = std::max(o.capacity, pplCtx);
    eng::Model pm(model, spv, o);
    size_t chunks = toks.size() / pplCtx;
    if (pplChunks > 0) chunks = std::min<size_t>(chunks, size_t(pplChunks));
    double nll = 0;
    size_t count = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (size_t ch = 0; ch < chunks; ++ch) {
      std::vector<uint32_t> ids(toks.begin() + ch * pplCtx, toks.begin() + (ch + 1) * pplCtx - 1);
      std::vector<uint32_t> tg(toks.begin() + ch * pplCtx + 1, toks.begin() + (ch + 1) * pplCtx);
      pm.reset();
      auto lp = pm.prefill_logprobs(ids, tg);
      for (size_t i = pplCtx / 2 - 1; i < lp.size(); ++i) nll -= lp[i], ++count;
      std::fprintf(stderr, "[%zu/%zu] ppl %.4f  (%.0f s)\n", ch + 1, chunks, std::exp(nll / double(count)),
                   std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    std::printf("PPL %.4f over %zu tokens (%zu chunks of %u)\n", std::exp(nll / double(count)), count, chunks, pplCtx);
    return 0;
  }
  if (!probeA4.empty()) {
    if (spv.empty()) spv = (std::filesystem::path(argv[0]).parent_path() / "spv").string();
    o.a4 = true;
    eng::Model pm(model, spv, o);
    const auto &w = pm.checkpoint().weight(probeA4);
    std::ifstream in(probeIn, std::ios::binary | std::ios::ate);
    uint32_t Tn = uint32_t(size_t(in.tellg()) / 4 / w.k);
    std::vector<float> x(size_t(Tn) * w.k);
    in.seekg(0);
    in.read(reinterpret_cast<char *>(x.data()), std::streamsize(x.size() * 4));
    auto y = pm.probe_a4(probeA4, x, Tn);
    std::ofstream(probeOut, std::ios::binary).write(reinterpret_cast<const char *>(y.data()), std::streamsize(y.size() * 4));
    return 0;
  }
  if (!probeW.empty()) {
    if (spv.empty()) spv = (std::filesystem::path(argv[0]).parent_path() / "spv").string();
    eng::Model pm(model, spv, o);
    std::ifstream in(probeIn, std::ios::binary);
    std::vector<float> x(pm.checkpoint().weight(probeW).k);
    in.read(reinterpret_cast<char *>(x.data()), std::streamsize(x.size() * 4));
    auto y = pm.probe(probeW, probeE, x);
    std::ofstream(probeOut, std::ios::binary).write(reinterpret_cast<const char *>(y.data()), std::streamsize(y.size() * 4));
    return 0;
  }
  if (serve) {
    if (spv.empty()) spv = (std::filesystem::path(argv[0]).parent_path() / "spv").string();
    eng::Model sm(model, spv, o);
    return eng::serve_stdio(sm);
  }
  if (model.empty() || ids.empty())
    throw std::runtime_error("usage: engine --model M.gguf --ids a,b,c [--gen N]");
  if (spv.empty())
    spv = (std::filesystem::path(argv[0]).parent_path() / "spv").string();

  auto t0 = std::chrono::steady_clock::now();
  eng::Model m(model, spv, o);
  auto t1 = std::chrono::steady_clock::now();
  std::fprintf(stderr, "load %.1f s\n", std::chrono::duration<double>(t1 - t0).count());

  std::ofstream lf, hf;
  if (!logitsFile.empty()) lf.open(logitsFile, std::ios::binary);
  if (!hiddenFile.empty()) hf.open(hiddenFile, std::ios::binary);

  uint32_t tok = 0;
  std::vector<float> logits;
  auto run = [&](uint32_t id, bool record) {
    auto s = std::chrono::steady_clock::now();
    if (hiddenLayer >= 0) {
      auto h = m.step(id, hiddenLayer);
      hf.write(reinterpret_cast<const char *>(h.data()), std::streamsize(h.size() * 4));
      return;
    }
    logits = m.step(id);
    if (o.trace) {
      std::ofstream tf(traceFile, std::ios::binary | std::ios::app);
      tf.write(reinterpret_cast<const char *>(m.last_trace().data()), std::streamsize(m.last_trace().size() * 4));
    }
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - s).count();
    if (record && lf) lf.write(reinterpret_cast<const char *>(logits.data()), std::streamsize(logits.size() * 4));
    tok = uint32_t(std::max_element(logits.begin(), logits.end()) - logits.begin());
    std::fprintf(stderr, "pos %u  %.2f ms  -> %u\n", m.position() - 1, ms, tok);
    if (o.timing) {
      for (auto &[k, v] : m.last_timing()) std::fprintf(stderr, "   %-12s %8.3f ms\n", k.c_str(), v);
    }
  };
  if (checkDecode) {
    // Decode-vs-prefill consistency at the end of a long prompt: the last
    // token through the decode path (attn_dec) and through the batched path
    // (flash attention), from the same prefix state.
    // (Two tokens: a one-token prefill would itself take the decode path.)
    std::vector<uint32_t> head(ids.begin(), ids.end() - 2);
    m.prefill(head);
    m.snapshot(0);
    m.step(ids[ids.size() - 2]);
    std::vector<float> a = m.step(ids.back());
    m.restore(0);
    m.prefill({ids[ids.size() - 2], ids.back()});
    std::vector<float> b = m.current_logits();
    auto lsm = [](const std::vector<float> &x) {
      double mx = *std::max_element(x.begin(), x.end()), s = 0;
      for (float v : x) s += std::exp(v - mx);
      std::vector<double> r(x.size());
      for (size_t i = 0; i < x.size(); ++i) r[i] = x[i] - mx - std::log(s);
      return r;
    };
    auto la = lsm(a), lb = lsm(b);
    double kl = 0;
    for (size_t i = 0; i < la.size(); ++i) kl += std::exp(lb[i]) * (lb[i] - la[i]);
    size_t ta = std::max_element(a.begin(), a.end()) - a.begin(), tb = std::max_element(b.begin(), b.end()) - b.begin();
    std::printf("check-decode n=%zu KL(prefill||decode)=%.3e argmax %zu %zu\n", ids.size(), kl, ta, tb);
    return 0;
  }
  if (prefillMode) {
    // Batched prompt, then greedy continuation from its last logits.
    auto s = std::chrono::steady_clock::now();
    m.prefill(ids);
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - s).count();
    std::fprintf(stderr, "prefill %zu tokens %.3f s (%.1f tok/s)\n", ids.size(), sec, ids.size() / sec);
    if (o.timing)
      for (auto &[k, v] : m.last_timing()) std::fprintf(stderr, "   %-12s %8.1f ms\n", k.c_str(), v);
    logits = m.current_logits();
    if (lf) lf.write(reinterpret_cast<const char *>(logits.data()), std::streamsize(logits.size() * 4));
    tok = uint32_t(std::max_element(logits.begin(), logits.end()) - logits.begin());
  } else {
    for (std::size_t i = 0; i < ids.size(); ++i)
      run(ids[i], i + 1 == ids.size() || !lf ? i + 1 == ids.size() : false);
  }
  if (hiddenLayer >= 0) return 0;
  std::vector<uint32_t> out{tok};
  for (int g = 1; g < gen; ++g) {
    run(tok, true);
    out.push_back(tok);
  }
  for (std::size_t i = 0; i < out.size(); ++i)
    std::printf("%s%u", i ? "," : "", out[i]);
  std::printf("\n");
  return 0;
} catch (const std::exception &e) {
  std::fprintf(stderr, "error: %s\n", e.what());
  return 1;
}
