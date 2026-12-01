// Fit one FP32 matrix with the GPU SHI4 fitter and write codes and scales.
//   test_fit fit.hsaco W.f32 N K SIGNS.f32 OUT_PREFIX
#include "../src/shi4_fit.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>

template <class T> static std::vector<T> slurp(const char *path, size_t n) {
  std::vector<T> v(n);
  std::ifstream(path, std::ios::binary).read(reinterpret_cast<char *>(v.data()), std::streamsize(n * sizeof(T)));
  return v;
}
template <class T> static void dump(const std::string &path, const std::vector<T> &v) {
  std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char *>(v.data()), std::streamsize(v.size() * sizeof(T)));
}

int main(int argc, char **argv) {
  if (argc != 7) { std::fprintf(stderr, "usage: test_fit fit.hsaco W.f32 N K SIGNS.f32 OUT\n"); return 2; }
  hrt::Runtime rt;
  rt.load(argv[1]);
  uint32_t N = uint32_t(std::stoul(argv[3])), K = uint32_t(std::stoul(argv[4]));
  auto w = slurp<float>(argv[2], size_t(N) * K);
  auto s = slurp<float>(argv[5], K);
  fit::Fitter f(rt);
  auto t0 = std::chrono::steady_clock::now();
  auto r = f.fit(nullptr, w.data(), 1, N, K, s);
  double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("fit %ux%u in %.3f s: relative error %.4f%%\n", N, K, sec, 100 * std::sqrt(r.loss[0] / r.norm[0]));
  std::string o = argv[6];
  dump(o + ".q", r.q); dump(o + ".r", r.r); dump(o + ".co", r.co); dump(o + ".ci", r.ci);
  return 0;
}
