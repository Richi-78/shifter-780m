#include "hsa_rt.hpp"

#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#include <cstring>
#include <sys/prctl.h>
#include <fstream>
#include <vector>

namespace hrt {

static void check(hsa_status_t s, const char *what) {
  if (s != HSA_STATUS_SUCCESS) {
    const char *m = nullptr;
    hsa_status_string(s, &m);
    throw Error(std::string(what) + ": " + (m ? m : "HSA error"));
  }
}

struct Runtime::Impl {
  hsa_agent_t gpu{}, cpu{};
  bool haveGpu = false, haveCpu = false;
  hsa_amd_memory_pool_t devPool{}, hostPool{};
  bool haveDev = false, haveHost = false;
  hsa_queue_t *queue = nullptr;
  std::vector<hsa_executable_t> exes;
  std::vector<hsa_code_object_reader_t> readers;
  std::map<std::string, Kernel> kernels;
  void *kernarg = nullptr;
  hsa_signal_t signal{};
};

static hsa_status_t on_agent(hsa_agent_t a, void *data) {
  auto *p = static_cast<Runtime::Impl *>(data);
  hsa_device_type_t t;
  hsa_agent_get_info(a, HSA_AGENT_INFO_DEVICE, &t);
  if (t == HSA_DEVICE_TYPE_GPU && !p->haveGpu) p->gpu = a, p->haveGpu = true;
  if (t == HSA_DEVICE_TYPE_CPU && !p->haveCpu) p->cpu = a, p->haveCpu = true;
  return HSA_STATUS_SUCCESS;
}

static hsa_status_t on_gpu_pool(hsa_amd_memory_pool_t pool, void *data) {
  auto *p = static_cast<Runtime::Impl *>(data);
  hsa_amd_segment_t seg;
  uint32_t flags = 0;
  hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &seg);
  if (seg != HSA_AMD_SEGMENT_GLOBAL) return HSA_STATUS_SUCCESS;
  hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags);
  if ((flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED) && !p->haveDev)
    p->devPool = pool, p->haveDev = true;
  return HSA_STATUS_SUCCESS;
}

static hsa_status_t on_cpu_pool(hsa_amd_memory_pool_t pool, void *data) {
  auto *p = static_cast<Runtime::Impl *>(data);
  hsa_amd_segment_t seg;
  uint32_t flags = 0;
  hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &seg);
  if (seg != HSA_AMD_SEGMENT_GLOBAL) return HSA_STATUS_SUCCESS;
  hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags);
  if ((flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT) && !p->haveHost)
    p->hostPool = pool, p->haveHost = true;
  return HSA_STATUS_SUCCESS;
}

Runtime::Runtime() : p_(new Impl) {
  // No transparent huge pages in this process: khugepaged migrating pages
  // under ROCr's pinned host structures forced KFD queue evictions that the
  // gfx1103 MES firmware failed to service (GPU reset, 2026-12-01).
  prctl(PR_SET_THP_DISABLE, 1, 0, 0, 0);
  check(hsa_init(), "hsa_init");
  check(hsa_iterate_agents(on_agent, p_), "hsa_iterate_agents");
  if (!p_->haveGpu || !p_->haveCpu)
    throw Error("no HSA GPU/CPU agent");
  char n[64] = {};
  hsa_agent_get_info(p_->gpu, HSA_AGENT_INFO_NAME, n);
  name_ = n;
  hsa_agent_get_info(p_->gpu, hsa_agent_info_t(HSA_AMD_AGENT_INFO_COMPUTE_UNIT_COUNT), &cus_);
  check(hsa_amd_agent_iterate_memory_pools(p_->gpu, on_gpu_pool, p_), "gpu pools");
  check(hsa_amd_agent_iterate_memory_pools(p_->cpu, on_cpu_pool, p_), "cpu pools");
  if (!p_->haveDev || !p_->haveHost)
    throw Error("missing HSA memory pools");
  check(hsa_queue_create(p_->gpu, 256, HSA_QUEUE_TYPE_SINGLE, nullptr, nullptr, UINT32_MAX,
                         UINT32_MAX, &p_->queue),
        "hsa_queue_create");
  check(hsa_amd_profiling_set_profiler_enabled(p_->queue, 1), "profiling");
  p_->kernarg = alloc_host(4096);
  check(hsa_signal_create(1, 0, nullptr, &p_->signal), "signal");
}

Runtime::~Runtime() {
  if (!p_)
    return;
  hsa_signal_destroy(p_->signal);
  free(p_->kernarg);
  for (auto e : p_->exes) hsa_executable_destroy(e);
  for (auto r : p_->readers) hsa_code_object_reader_destroy(r);
  if (p_->queue) hsa_queue_destroy(p_->queue);
  hsa_shut_down();
  delete p_;
}

void Runtime::load(const std::filesystem::path &path) {
  std::ifstream in(path, std::ios::binary);
  if (!in)
    throw Error("cannot open " + path.string());
  std::string blob((std::istreambuf_iterator<char>(in)), {});
  hsa_code_object_reader_t reader;
  check(hsa_code_object_reader_create_from_memory(blob.data(), blob.size(), &reader), "reader");
  hsa_executable_t exe;
  check(hsa_executable_create_alt(HSA_PROFILE_FULL, HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT,
                                  nullptr, &exe),
        "executable");
  check(hsa_executable_load_agent_code_object(exe, p_->gpu, reader, nullptr, nullptr),
        ("load " + path.string()).c_str());
  check(hsa_executable_freeze(exe, nullptr), "freeze");
  p_->readers.push_back(reader);
  p_->exes.push_back(exe);
}

const Kernel &Runtime::kernel(const std::string &name) {
  auto it = p_->kernels.find(name);
  if (it != p_->kernels.end())
    return it->second;
  for (auto exe : p_->exes) {
    hsa_executable_symbol_t sym;
    if (hsa_executable_get_symbol_by_name(exe, (name + ".kd").c_str(), &p_->gpu, &sym) !=
        HSA_STATUS_SUCCESS)
      continue;
    Kernel k;
    hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, &k.object);
    hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE, &k.kernarg);
    hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_GROUP_SEGMENT_SIZE, &k.group);
    hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_PRIVATE_SEGMENT_SIZE, &k.priv);
    return p_->kernels[name] = k;
  }
  throw Error("no kernel " + name);
}

void *Runtime::alloc_device(std::size_t bytes) {
  void *p = nullptr;
  check(hsa_amd_memory_pool_allocate(p_->devPool, (bytes + 255) & ~std::size_t(255), 0, &p),
        "device alloc");
  return p;
}

void *Runtime::alloc_host(std::size_t bytes) {
  void *p = nullptr;
  check(hsa_amd_memory_pool_allocate(p_->hostPool, (bytes + 255) & ~std::size_t(255), 0, &p),
        "host alloc");
  check(hsa_amd_agents_allow_access(1, &p_->gpu, nullptr, p), "allow access");
  return p;
}

void Runtime::free(void *p) {
  if (p)
    hsa_amd_memory_pool_free(p);
}

void Runtime::copy(void *dst, const void *src, std::size_t bytes) {
  check(hsa_memory_copy(dst, src, bytes), "hsa_memory_copy");
}

double Runtime::dispatch(const Kernel &k, const void *args, std::size_t argBytes, uint32_t gx,
                         uint32_t gy, uint32_t gz, uint32_t threads) {
  if (argBytes > 4096)
    throw Error("kernarg block too large");
  std::memcpy(p_->kernarg, args, argBytes);
  hsa_signal_store_relaxed(p_->signal, 1);
  uint64_t idx = hsa_queue_add_write_index_relaxed(p_->queue, 1);
  auto *pkt = static_cast<hsa_kernel_dispatch_packet_t *>(p_->queue->base_address) +
              (idx % p_->queue->size);
  std::memset(reinterpret_cast<char *>(pkt) + 4, 0, sizeof(*pkt) - 4);
  pkt->setup = 3 << HSA_KERNEL_DISPATCH_PACKET_SETUP_DIMENSIONS;
  pkt->workgroup_size_x = uint16_t(threads);
  pkt->workgroup_size_y = pkt->workgroup_size_z = 1;
  pkt->grid_size_x = gx * threads;
  pkt->grid_size_y = gy;
  pkt->grid_size_z = gz;
  pkt->kernel_object = k.object;
  pkt->kernarg_address = p_->kernarg;
  pkt->group_segment_size = k.group;
  pkt->private_segment_size = k.priv;
  pkt->completion_signal = p_->signal;
  uint16_t header = (HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE) |
                    (1 << HSA_PACKET_HEADER_BARRIER) |
                    (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) |
                    (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE);
  __atomic_store_n(reinterpret_cast<uint32_t *>(pkt), header | (uint32_t(pkt->setup) << 16),
                   __ATOMIC_RELEASE);
  hsa_signal_store_screlease(p_->queue->doorbell_signal, int64_t(idx));
  while (hsa_signal_wait_scacquire(p_->signal, HSA_SIGNAL_CONDITION_LT, 1, UINT64_MAX,
                                   HSA_WAIT_STATE_BLOCKED) != 0) {
  }
  hsa_amd_profiling_dispatch_time_t t{};
  double sec = 0;
  if (hsa_amd_profiling_get_dispatch_time(p_->gpu, p_->signal, &t) == HSA_STATUS_SUCCESS) {
    uint64_t freq = 1;
    hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &freq);
    sec = double(t.end - t.start) / double(freq);
  }
  return sec;
}

void *Runtime::import_dmabuf(int fd, std::size_t *bytes) {
  void *ptr = nullptr;
  size_t metaSize = 0;
  void *meta = nullptr;
  check(hsa_amd_interop_map_buffer(1, &p_->gpu, fd, 0, bytes, &ptr, &metaSize,
                                   const_cast<const void **>(&meta)),
        "hsa_amd_interop_map_buffer");
  return ptr;
}

void Runtime::unimport(void *p) {
  if (p)
    hsa_amd_interop_unmap_buffer(p);
}

} // namespace hrt
