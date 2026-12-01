// HSA host for the gfx1103 WMMA probes in wmma.hip (built device-only with
// system clang). Verifies v_wmma_i32_16x16x16_iu4 / _iu8 against a CPU
// product and measures their throughput.
//   hsa_wmma wmma.hsaco
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#define CHECK(x)                                                                  \
  do {                                                                            \
    hsa_status_t s_ = (x);                                                        \
    if (s_ != HSA_STATUS_SUCCESS) {                                               \
      const char *m_ = nullptr;                                                   \
      hsa_status_string(s_, &m_);                                                 \
      std::fprintf(stderr, "%s failed: %s\n", #x, m_ ? m_ : "?");                 \
      std::exit(1);                                                               \
    }                                                                             \
  } while (0)

static hsa_agent_t gpu, cpu;
static hsa_amd_memory_pool_t sysPool;
static bool gotGpu = false, gotCpu = false, gotPool = false;

static hsa_status_t find_agents(hsa_agent_t a, void *) {
  hsa_device_type_t t;
  hsa_agent_get_info(a, HSA_AGENT_INFO_DEVICE, &t);
  if (t == HSA_DEVICE_TYPE_GPU && !gotGpu) gpu = a, gotGpu = true;
  if (t == HSA_DEVICE_TYPE_CPU && !gotCpu) cpu = a, gotCpu = true;
  return HSA_STATUS_SUCCESS;
}

// Fine-grained system pool that can hold kernargs: host-visible buffers.
static hsa_status_t find_pool(hsa_amd_memory_pool_t p, void *) {
  hsa_amd_segment_t seg;
  uint32_t flags = 0;
  hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &seg);
  if (seg != HSA_AMD_SEGMENT_GLOBAL) return HSA_STATUS_SUCCESS;
  hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags);
  if ((flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT) && !gotPool) sysPool = p, gotPool = true;
  return HSA_STATUS_SUCCESS;
}

static void *alloc(size_t n) {
  void *p = nullptr;
  CHECK(hsa_amd_memory_pool_allocate(sysPool, n, 0, &p));
  CHECK(hsa_amd_agents_allow_access(1, &gpu, nullptr, p));
  std::memset(p, 0, n);
  return p;
}

struct Kernel {
  uint64_t object;
  uint32_t kernarg, group, priv;
};

static Kernel kernel(hsa_executable_t exe, const char *name) {
  hsa_executable_symbol_t sym;
  CHECK(hsa_executable_get_symbol_by_name(exe, (std::string(name) + ".kd").c_str(), &gpu, &sym));
  Kernel k;
  hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, &k.object);
  hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE, &k.kernarg);
  hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_GROUP_SEGMENT_SIZE, &k.group);
  hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_PRIVATE_SEGMENT_SIZE, &k.priv);
  return k;
}

static hsa_queue_t *queue;

// Launch grid of `groups` workgroups of `threads` work-items; wait for completion.
static double launch(const Kernel &k, const void *args, size_t argBytes, uint32_t groups, uint32_t threads) {
  void *ka = alloc(k.kernarg < 256 ? 256 : k.kernarg);
  std::memcpy(ka, args, argBytes);
  hsa_signal_t done;
  CHECK(hsa_signal_create(1, 0, nullptr, &done));
  uint64_t idx = hsa_queue_add_write_index_relaxed(queue, 1);
  auto *pkt = static_cast<hsa_kernel_dispatch_packet_t *>(queue->base_address) + (idx % queue->size);
  std::memset(reinterpret_cast<char *>(pkt) + 4, 0, sizeof(*pkt) - 4);
  pkt->setup = 1 << HSA_KERNEL_DISPATCH_PACKET_SETUP_DIMENSIONS;
  pkt->workgroup_size_x = uint16_t(threads);
  pkt->workgroup_size_y = pkt->workgroup_size_z = 1;
  pkt->grid_size_x = groups * threads;
  pkt->grid_size_y = pkt->grid_size_z = 1;
  pkt->kernel_object = k.object;
  pkt->kernarg_address = ka;
  pkt->group_segment_size = k.group;
  pkt->private_segment_size = k.priv;
  pkt->completion_signal = done;
  uint16_t header = (HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE) |
                    (1 << HSA_PACKET_HEADER_BARRIER) |
                    (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) |
                    (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE);
  auto t0 = std::chrono::steady_clock::now();
  __atomic_store_n(reinterpret_cast<uint32_t *>(pkt), header | (uint32_t(pkt->setup) << 16), __ATOMIC_RELEASE);
  hsa_signal_store_screlease(queue->doorbell_signal, int64_t(idx));
  while (hsa_signal_wait_scacquire(done, HSA_SIGNAL_CONDITION_LT, 1, UINT64_MAX, HSA_WAIT_STATE_ACTIVE) != 0) {
  }
  double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  hsa_signal_destroy(done);
  hsa_amd_memory_pool_free(ka);
  return s;
}

// Pack a 16x16 operand: `row(r)` gives the 16 values lane r holds (A: row r,
// B: column r), `bits` per value, little-endian within dwords.
static void pack(int *dst, int bits, int (*m)[16], bool rows) {
  int perDword = 32 / bits;
  for (int r = 0; r < 16; ++r)
    for (int k = 0; k < 16; ++k) {
      int v = rows ? m[r][k] : m[k][r];
      uint32_t &d = reinterpret_cast<uint32_t *>(dst)[r * (16 / perDword) + k / perDword];
      d |= (uint32_t(v) & ((1u << bits) - 1)) << ((k % perDword) * bits);
    }
}

static bool verify(const Kernel &k, int bits, std::mt19937 &rng) {
  int A[16][16], B[16][16], C[16][16] = {};
  int lo = -(1 << (bits - 1)), hi = (1 << (bits - 1)) - 1;
  std::uniform_int_distribution<int> d(lo, hi);
  for (auto &r : A) for (int &v : r) v = d(rng);
  for (auto &r : B) for (int &v : r) v = d(rng);
  // Include the extremes to exercise sign handling.
  A[0][0] = lo; B[0][0] = lo; A[1][1] = hi; B[1][1] = hi;
  for (int i = 0; i < 16; ++i)
    for (int j = 0; j < 16; ++j)
      for (int t = 0; t < 16; ++t) C[i][j] += A[i][t] * B[t][j];
  int words = 16 * 16 * bits / 32;
  int *a = static_cast<int *>(alloc(words * 4)), *b = static_cast<int *>(alloc(words * 4));
  int *c = static_cast<int *>(alloc(256 * 4));
  pack(a, bits, A, true);
  pack(b, bits, B, false);
  struct { void *a, *b, *c; } args{a, b, c};
  launch(k, &args, sizeof args, 1, 32);
  int bad = 0, badT = 0;
  for (int i = 0; i < 16; ++i)
    for (int j = 0; j < 16; ++j) {
      bad += c[i * 16 + j] != C[i][j];
      badT += c[i * 16 + j] != C[j][i];
    }
  std::printf("  int%d 16x16x16: %d/256 mismatches (transposed layout: %d)  C[0][0]=%d (expect %d)\n",
              bits, bad, badT, c[0], C[0][0]);
  return bad == 0;
}

int main(int argc, char **argv) {
  const char *path = argc > 1 ? argv[1] : "wmma.hsaco";
  CHECK(hsa_init());
  CHECK(hsa_iterate_agents(find_agents, nullptr));
  if (!gotGpu) { std::fprintf(stderr, "no GPU agent\n"); return 1; }
  char name[64] = {}, product[64] = {};
  uint32_t cus = 0, clock = 0;
  hsa_agent_get_info(gpu, HSA_AGENT_INFO_NAME, name);
  hsa_agent_get_info(gpu, hsa_agent_info_t(HSA_AMD_AGENT_INFO_PRODUCT_NAME), product);
  hsa_agent_get_info(gpu, hsa_agent_info_t(HSA_AMD_AGENT_INFO_COMPUTE_UNIT_COUNT), &cus);
  hsa_agent_get_info(gpu, hsa_agent_info_t(HSA_AMD_AGENT_INFO_MAX_CLOCK_FREQUENCY), &clock);
  std::printf("agent: %s (%s), %u CUs, max clock %u MHz\n", name, product, cus, clock);
  CHECK(hsa_amd_agent_iterate_memory_pools(cpu, find_pool, nullptr));
  if (!gotPool) { std::fprintf(stderr, "no kernarg pool\n"); return 1; }

  std::ifstream in(path, std::ios::binary);
  std::string blob((std::istreambuf_iterator<char>(in)), {});
  hsa_code_object_reader_t reader;
  CHECK(hsa_code_object_reader_create_from_memory(blob.data(), blob.size(), &reader));
  hsa_executable_t exe;
  CHECK(hsa_executable_create_alt(HSA_PROFILE_FULL, HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT, nullptr, &exe));
  CHECK(hsa_executable_load_agent_code_object(exe, gpu, reader, nullptr, nullptr));
  CHECK(hsa_executable_freeze(exe, nullptr));
  CHECK(hsa_queue_create(gpu, 64, HSA_QUEUE_TYPE_SINGLE, nullptr, nullptr, UINT32_MAX, UINT32_MAX, &queue));

  std::mt19937 rng(1234);
  std::printf("correctness (CPU reference):\n");
  bool ok4 = true, ok8 = true;
  for (int r = 0; r < 3; ++r) ok4 &= verify(kernel(exe, "wmma_iu4"), 4, rng);
  for (int r = 0; r < 3; ++r) ok8 &= verify(kernel(exe, "wmma_iu8"), 8, rng);

  std::printf("throughput (each WMMA = 16*16*16 MACs = 8192 ops):\n");
  const uint32_t threads = 256, groups = cus * 64;
  int *out = static_cast<int *>(alloc(size_t(groups) * threads * 4));
  for (const char *kn : {"bench_iu8", "bench_iu4", "bench_iu8", "bench_iu4"}) {
    Kernel k = kernel(exe, kn);
    int iters = 2048;
    struct { void *out; int iters; } args{out, iters};
    launch(k, &args, sizeof args, groups, threads); // warm
    double best = 1e9;
    for (int r = 0; r < 3; ++r) best = std::min(best, launch(k, &args, sizeof args, groups, threads));
    double waves = double(groups) * threads / 32;
    double ops = waves * iters * 4 * 8192.0;
    std::printf("  %-9s %8.3f ms  %6.2f TOPS\n", kn, best * 1e3, ops / best / 1e12);
  }
  std::printf("result: int4 %s, int8 %s\n", ok4 ? "CORRECT" : "WRONG", ok8 ? "CORRECT" : "WRONG");
  hsa_queue_destroy(queue);
  hsa_executable_destroy(exe);
  hsa_code_object_reader_destroy(reader);
  hsa_shut_down();
  return ok4 && ok8 ? 0 : 1;
}
