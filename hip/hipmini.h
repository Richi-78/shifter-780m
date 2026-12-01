// Minimal HIP device-side vocabulary for code objects built by the system
// clang with -nogpulib -nogpuinc (no ROCm headers): kernel/shared qualifiers,
// thread indices, barriers and vector types for the WMMA builtins.
#pragma once

#define __global__ __attribute__((global))
#define __device__ __attribute__((device))
#define __shared__ __attribute__((shared))
#define DEV static __device__ inline __attribute__((always_inline))

typedef int v2i __attribute__((ext_vector_type(2)));
typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v8i __attribute__((ext_vector_type(8)));
typedef unsigned int u32;
typedef unsigned long long u64;
typedef signed char i8;
typedef unsigned char u8;
typedef unsigned short u16;

DEV u32 tid_x() { return __builtin_amdgcn_workitem_id_x(); }
DEV u32 bid_x() { return __builtin_amdgcn_workgroup_id_x(); }
DEV u32 bid_y() { return __builtin_amdgcn_workgroup_id_y(); }
DEV u32 bid_z() { return __builtin_amdgcn_workgroup_id_z(); }

DEV void sync_threads() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
}

DEV float bf16f(u16 x) { return __builtin_bit_cast(float, u32(x) << 16); }

// 16x16x16 WMMA, wave32. A: lane l holds row l%16 (16 K values), B: lane l
// holds column l%16; C/D element i of lane l is [2*i + l/16][l%16].
DEV v8i wmma4(v2i a, v2i b, v8i c) { return __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a, true, b, c, false); }
DEV v8i wmma8(v4i a, v4i b, v8i c) { return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false); }
