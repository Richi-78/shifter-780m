// Minimal HSA (ROCr) runtime for native gfx1103 code objects: one GPU agent,
// one queue, memory from the GPU's coarse-grained pool or the host kernarg
// pool, synchronous dispatches. Used for kernels Vulkan cannot express
// (v_wmma_i32_16x16x16_iu4).
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <stdexcept>
#include <string>

namespace hrt {

struct Error : std::runtime_error {
  using std::runtime_error::runtime_error;
};

struct Kernel {
  uint64_t object = 0;
  uint32_t kernarg = 0, group = 0, priv = 0;
};

class Runtime {
public:
  Runtime();
  ~Runtime();
  Runtime(const Runtime &) = delete;
  Runtime &operator=(const Runtime &) = delete;

  std::string name() const { return name_; }
  uint32_t compute_units() const { return cus_; }

  void load(const std::filesystem::path &codeObject);
  const Kernel &kernel(const std::string &name);

  void *alloc_device(std::size_t bytes); // GPU coarse-grained (fast, not host visible)
  void *alloc_host(std::size_t bytes);   // host fine-grained, GPU accessible
  void free(void *p);
  void copy(void *dst, const void *src, std::size_t bytes); // any direction, blocking

  // Dispatch grid (gx, gy, gz) of workgroups of `threads` work-items with the
  // kernarg block `args` (size `argBytes`); blocks until complete. Returns
  // the GPU execution time in seconds (from the completion signal timestamps).
  double dispatch(const Kernel &k, const void *args, std::size_t argBytes, uint32_t gx,
                  uint32_t gy, uint32_t gz, uint32_t threads);

  // Import a dma-buf (e.g. exported Vulkan memory) into the GPU address space.
  void *import_dmabuf(int fd, std::size_t *bytes);
  void unimport(void *p);

  struct Impl; // public so the C callbacks in hsa_rt.cpp can name it

private:
  Impl *p_;
  std::string name_;
  uint32_t cus_ = 0;
};

} // namespace hrt
