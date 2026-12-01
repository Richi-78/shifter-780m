# gfx1103 WMMA probe (INT4 and INT8)

Proves that the Radeon 780M (gfx1103) executes `v_wmma_i32_16x16x16_iu4`
correctly and at twice the INT8 rate, without a ROCm install or sudo.

- `wmma.hip`: HIP kernels compiled device-only by the system clang
  (`clang -x hip --offload-arch=gfx1103 --offload-device-only
  --no-gpu-bundle-output -nogpulib -nogpuinc -O3 -o wmma.hsaco wmma.hip`).
  `llvm-objdump -d --mcpu=gfx1103 wmma.hsaco` shows the native
  `v_wmma_i32_16x16x16_iu4` / `_iu8` instructions; target
  `amdgcn-amd-amdhsa--gfx1103`, wavefront size 32.
- `hsa_wmma.cpp`: host program on the HSA runtime (ROCr 7.2.4) extracted
  from Arch packages into `../rocr-local/root` (hsa-rocr, rocm-core,
  rocprofiler-register, fmt, google-glog, gflags; checked against the pacman
  sync database SHA-256). Build:
  `R=$(realpath ../rocr-local/root); c++ -O2 -std=c++17 -I$R/opt/rocm/include hsa_wmma.cpp -o hsa_wmma -L$R/opt/rocm/lib -Wl,-rpath-link,$R/usr/lib -lhsa-runtime64 -Wl,--disable-new-dtags,-rpath,$R/opt/rocm/lib:$R/usr/lib`

Result (2026-12-01): 16x16x16 products bit-exact against a CPU reference for
signed INT4 and INT8 (3 random matrices each, including the -8 / -128
extremes). Register-resident throughput on 12 CUs at up to 2.6 GHz:
INT8 15.4 TOPS, INT4 30.8 TOPS (2.0x). Vulkan/RADV (Mesa 26.2.5) exposes
only FP16 and INT8 cooperative matrices, so INT4 WMMA is reachable from HIP/HSA
code objects, not from SPIR-V.
