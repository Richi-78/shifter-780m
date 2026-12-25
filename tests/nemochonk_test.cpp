// Deterministic Nano component checks; no GGUF or model download required.
#include "../src/nemo_router.hpp"
#include "../src/vk.hpp"

#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {
void require(bool ok, const char *why) {
  if (!ok) throw std::runtime_error(why);
}

void router() {
  using namespace eng::nemo;
  float logit[experts]{}, bias[experts]{}, weights[topK]{};
  logit[511] = -std::log(3.0f); // prob .25, below the other 511 ties at .5
  bias[511] = 0.4f;
  auto ids = route(logit, bias, 3.16f, weights);
  require(ids[0] == 511, "bias not applied in sigmoid score space");
  for (uint32_t j = 1; j < topK; ++j) require(ids[j] == j-1, "router tie break");
  require(std::abs(weights[0] - 3.16f * .25f / 4.75f) < 1e-6f, "bias leaked into weights");
  require(std::abs(std::accumulate(weights, weights + topK, 0.f) - 3.16f) < 1e-5f, "weight scale");
}

void grouping() {
  using namespace eng::nemo;
  for (uint32_t tokens = 1; tokens <= maxBatch; ++tokens) {
    for (uint32_t step : {0u, 3u, topK}) {
      std::vector<uint32_t> ids(tokens * topK), order(ids.size());
      // Identical, overlapping and disjoint top-k sets, including expert 511.
      for (uint32_t i = 0; i < ids.size(); ++i)
        ids[i] = experts - 1 - ((i / topK) * step + i % topK);
      auto plan = group_experts(ids, order);
      std::vector<bool> seen(ids.size());
      size_t cursor = 0;
      for (size_t bin = 0; bin < plan.tiles.size(); ++bin) {
        for (unsigned j = 0; j < plan.tiles[bin]; ++j) {
          auto expert = ids.at(order.at(cursor));
          for (unsigned k = 0; k < plan.widths[bin]; ++k) {
            auto slot = order.at(cursor++);
            require(!seen.at(slot) && ids.at(slot) == expert, "duplicate or mixed expert tile");
            seen[slot] = true;
          }
        }
      }
      require(cursor == ids.size(), "incomplete expert permutation");
      if (!step) require(plan.tiles[0] == topK * (tokens / 4), "missed four-way reuse");
      if (step == topK) require(plan.tiles[2] == ids.size(), "grouped distinct experts");
    }
  }
}

void indexer(vk::Gpu &gpu) {
  struct Push { uint64_t scores, indices; uint32_t pos, stride, k; };
  auto pipe = gpu.pipeline("build/spv/qwen4_qsa_topk.spv", sizeof(Push), {1});
  for (auto [n, k] : {std::pair{9u, 3u}, {2049u, 2048u}, {8179u, 2048u}}) {
    std::vector<float> scores(n);
    std::vector<uint32_t> ref(n), got(k);
    std::iota(ref.begin(), ref.end(), 0);
    // Mostly negative, deliberate equal scores at the cutoff.
    for (uint32_t i = 0; i < n; ++i) scores[i] = float((i * 13) % 31) - 28;
    std::stable_sort(ref.begin(), ref.end(), [&](auto a, auto b) { return scores[a] > scores[b]; });
    ref.resize(k);
    std::sort(ref.begin(), ref.end());
    auto in = gpu.alloc(n * 4, "scores"), out = gpu.alloc(k * 4, "selection");
    gpu.upload(in, 0, scores.data(), n * 4);
    gpu.begin();
    gpu.dispatch(pipe, Push{in.address, out.address, n-1, n, k}, 1);
    gpu.submit_wait();
    gpu.download(out, 0, got.data(), k * 4);
    std::sort(got.begin(), got.end());
    require(ref == got, "DSA signed top-k mismatch");
    gpu.free(in);
    gpu.free(out);
  }
}

void gdp(vk::Gpu &gpu) {
  // Probe one recurrent head with nonzero history. The three updates use
  // different betas and values; only update zero should apply decay.
  struct Push { uint64_t qkv, alpha, beta, a, dt, state, gate, w, out; float eps, decayMin; };
  auto pipe = gpu.pipeline("build/spv/nemo_gdp.spv", sizeof(Push));
  auto data = gpu.alloc_host(32768 * 4, "GDP fixture");
  auto *p = static_cast<float *>(data.map);
  std::mt19937 gen(788);
  std::uniform_real_distribution<float> sample(-0.2f, 0.2f);
  for (int i = 0; i < 32768; ++i) p[i] = sample(gen);
  constexpr size_t alpha = 16896, beta = alpha+24, a = beta+72, dt = a+24, state = dt+24;
  constexpr size_t gate = state+128*64, norm = gate+64, out = norm+64;
  p[a] = -1.2f;
  const float decay = std::exp(p[a] * std::log1p(std::exp(p[alpha] + p[dt])));
  float ref[128*64], y[64]{};
  for (int i = 0; i < 128*64; ++i) ref[i] = p[state+i] * decay;
  for (int r = 0; r < 3; ++r) {
    const float *k = p + (1+r)*3072, *v = p + 12288 + r*1536;
    for (int j = 0; j < 64; ++j) {
      float dot = 0;
      for (int i = 0; i < 128; ++i) dot += k[i]*ref[i*64+j];
      float d = (v[j] - dot) / (1 + std::exp(-p[beta+24*r]));
      for (int i = 0; i < 128; ++i) ref[i*64+j] += k[i]*d;
    }
  }
  float ss = 0;
  for (int j = 0; j < 64; ++j) {
    for (int i = 0; i < 128; ++i) y[j] += p[i]*ref[i*64+j];
    y[j] *= p[gate+j] / (1 + std::exp(-p[gate+j])) / std::sqrt(128.f);
    ss += y[j]*y[j];
  }
  auto A = [&](size_t i) { return data.address + 4*i; };
  Push push{A(0), A(alpha), A(beta), A(a), A(dt), A(state), A(gate), A(norm), A(out), 1e-5f, 0};
  gpu.begin();
  gpu.dispatch(pipe, push, 1);
  gpu.host_barrier();
  gpu.submit_wait();
  for (int i = 0; i < 128*64; ++i) require(std::abs(p[state+i]-ref[i]) < 1e-5f, "GDP state mismatch");
  for (int j = 0; j < 64; ++j) {
    float expected = y[j] / std::sqrt(ss/64 + push.eps) * p[norm+j];
    require(std::abs(p[out+j]-expected) < 1e-5f, "GDP gated RMSNorm mismatch");
  }
  gpu.free(data);
}
} // namespace

int main() try {
  router();
  grouping();
  vk::Gpu gpu;
  indexer(gpu);
  gdp(gpu);
  std::puts("NemoChonk: router, grouped experts, DSA and GDP OK");
} catch (const std::exception &e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 1;
}
