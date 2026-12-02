// Stdio worker for serve.py: one JSON request per input line, JSON replies.
//   {"op":"info"}                         -> {"vocab":..,"capacity":..,"pos":..}
//   {"op":"reset"}
//   {"op":"snapshot","slot":0,"kv":false} / {"op":"restore","slot":0} -> {"ok":bool,"pos":..}
//   {"op":"save_snapshot","slot":0,"path":"..."} / {"op":"load_snapshot","slot":0,"path":"..."} -> {"ok":bool}
//   {"op":"feed","ids":[...]}             -> {"pos":..}  (consumes the tokens)
//   {"op":"begin","stop":[ids],"temperature":..,"top_k":..,"top_p":..,
//    "min_p":..,"presence_penalty":..,"seed":..}  -> sampling for a request
//   {"op":"next"} -> {"tok":id,"consumed":bool,"pos":..}: samples from the
//        current logits and consumes the token unless it is a stop token
//        (or the context is full).
#include "serve.hpp"

#include "sampler.hpp"

#include <nlohmann/json.hpp>

#include <chrono>
#include <cstdio>
#include <iostream>
#include <string>
#include <unordered_set>

namespace eng {

using json = nlohmann::json;

static void reply(const json &j) {
  std::string s = j.dump();
  std::fwrite(s.data(), 1, s.size(), stdout);
  std::fputc('\n', stdout);
  std::fflush(stdout);
}

int serve_stdio(Model &m) {
  std::string line;
  std::mt19937_64 rng(0x5eed);
  SampleParams sp;
  std::unordered_set<uint32_t> stop, seen;
  reply({{"ready", true}, {"vocab", m.config().vocab}, {"capacity", m.capacity()}});
  while (std::getline(std::cin, line)) {
    if (line.empty())
      continue;
    try {
      json r = json::parse(line);
      std::string op = r.value("op", "");
      if (op == "info") {
        reply({{"vocab", m.config().vocab}, {"capacity", m.capacity()}, {"pos", m.position()}});
      } else if (op == "reset") {
        m.reset();
        reply({{"pos", m.position()}});
      } else if (op == "snapshot") {
        bool kv = r.value("kv", false);
        m.snapshot(r.value("slot", 0u), kv);
        reply({{"ok", true}, {"pos", m.position()}, {"kv", kv}});
      } else if (op == "restore") {
        bool ok = m.restore(r.value("slot", 0u));
        reply({{"ok", ok}, {"pos", m.position()}});
      } else if (op == "save_snapshot") {
        bool ok = m.save_snapshot(r.value("slot", 0u), r.at("path").get<std::string>());
        reply({{"ok", ok}});
      } else if (op == "load_snapshot") {
        bool ok = m.load_snapshot(r.value("slot", 0u), r.at("path").get<std::string>());
        reply({{"ok", ok}});
      } else if (op == "feed") {
        auto ids = r["ids"].get<std::vector<uint32_t>>();
        if (m.position() + ids.size() > m.capacity())
          throw std::runtime_error("context capacity exceeded");
        auto t0 = std::chrono::steady_clock::now();
        m.prefill(ids);
        double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        reply({{"pos", m.position()}, {"seconds", s}});
      } else if (op == "begin") {
        sp = SampleParams{};
        sp.temperature = r.value("temperature", 0.0f);
        sp.topK = r.value("top_k", 0u);
        sp.topP = r.value("top_p", 1.0f);
        sp.minP = r.value("min_p", 0.0f);
        sp.presence = r.value("presence_penalty", 0.0f);
        if (r.contains("seed") && !r["seed"].is_null())
          rng.seed(r["seed"].get<uint64_t>());
        stop.clear();
        if (r.contains("stop"))
          for (auto &t : r["stop"])
            stop.insert(t.get<uint32_t>());
        seen.clear();
        reply({{"ok", true}});
      } else if (op == "next") {
        const auto &logits = m.current_logits();
        if (logits.empty())
          throw std::runtime_error("next before any feed");
        uint32_t tok = sample(logits, sp, rng, seen);
        seen.insert(tok);
        bool consumed = false;
        if (!stop.count(tok) && m.position() < m.capacity()) {
          m.step(tok);
          consumed = true;
        }
        reply({{"tok", tok}, {"consumed", consumed}, {"pos", m.position()}});
      } else {
        reply({{"error", "unknown op " + op}});
      }
    } catch (const std::exception &e) {
      reply({{"error", e.what()}});
    }
  }
  return 0;
}

} // namespace eng
