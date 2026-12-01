// Minimal WMMA probes for gfx1103 (RDNA3, wave32), compiled device-only with
// system clang in HIP mode and launched through the HSA runtime (hsa_wmma.cpp).
//
// wmma_iu4: one wave computes C(16x16, int32) = A(16x16, int4) x B(16x16, int4)
// with v_wmma_i32_16x16x16_iu4. Operand layout (RDNA3 ISA, wave32): lane l
// holds row (l % 16) of A (and column (l % 16) of B) - 16 int4 = 2 dwords;
// lanes 16-31 repeat lanes 0-15. Result: 8 dwords per lane; for lane l,
// element i is C[2*i + l/16][l % 16].
#define __global__ __attribute__((global))
typedef int v2i __attribute__((ext_vector_type(2)));
typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v8i __attribute__((ext_vector_type(8)));

extern "C" __global__ void wmma_iu4(const int *a, const int *b, int *c) {
  unsigned l = __builtin_amdgcn_workitem_id_x() & 31, r = l % 16;
  v2i A = {a[r * 2], a[r * 2 + 1]};
  v2i B = {b[r * 2], b[r * 2 + 1]};
  v8i C = {0, 0, 0, 0, 0, 0, 0, 0};
  // (signed A, A, signed B, B, C, clamp)
  C = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, A, true, B, C, false);
  for (int i = 0; i < 8; ++i) c[(2 * i + l / 16) * 16 + r] = C[i];
}

extern "C" __global__ void wmma_iu8(const int *a, const int *b, int *c) {
  unsigned l = __builtin_amdgcn_workitem_id_x() & 31, r = l % 16;
  v4i A = {a[r * 4], a[r * 4 + 1], a[r * 4 + 2], a[r * 4 + 3]};
  v4i B = {b[r * 4], b[r * 4 + 1], b[r * 4 + 2], b[r * 4 + 3]};
  v8i C = {0, 0, 0, 0, 0, 0, 0, 0};
  C = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, A, true, B, C, false);
  for (int i = 0; i < 8; ++i) c[(2 * i + l / 16) * 16 + r] = C[i];
}

// Throughput: each wave runs `iters` dependent-chain-free WMMAs on 4
// independent accumulators (int4 and int8 variants), then writes a checksum.
extern "C" __global__ void bench_iu4(int *out, int iters) {
  unsigned l = __builtin_amdgcn_workitem_id_x();
  v2i A = {(int)(l * 0x11111111u), (int)(l * 0x01234567u)};
  v2i B = {(int)(l * 0x76543210u), (int)(l * 0x10101010u)};
  v8i C0 = {}, C1 = {}, C2 = {}, C3 = {};
  for (int i = 0; i < iters; ++i) {
    C0 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, A, true, B, C0, false);
    C1 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, B, true, A, C1, false);
    C2 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, A, true, A, C2, false);
    C3 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, B, true, B, C3, false);
  }
  int s = 0;
  for (int i = 0; i < 8; ++i) s += C0[i] ^ C1[i] ^ C2[i] ^ C3[i];
  out[__builtin_amdgcn_workgroup_id_x() * 256 + l] = s;
}

extern "C" __global__ void bench_iu8(int *out, int iters) {
  unsigned l = __builtin_amdgcn_workitem_id_x();
  v4i A = {(int)(l * 0x11111111u), (int)(l * 0x01234567u), (int)(l * 3u), (int)(l * 5u)};
  v4i B = {(int)(l * 0x76543210u), (int)(l * 0x10101010u), (int)(l * 7u), (int)(l * 9u)};
  v8i C0 = {}, C1 = {}, C2 = {}, C3 = {};
  for (int i = 0; i < iters; ++i) {
    C0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, A, true, B, C0, false);
    C1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, B, true, A, C1, false);
    C2 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, A, true, A, C2, false);
    C3 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, B, true, B, C3, false);
  }
  int s = 0;
  for (int i = 0; i < 8; ++i) s += C0[i] ^ C1[i] ^ C2[i] ^ C3[i];
  out[__builtin_amdgcn_workgroup_id_x() * 256 + l] = s;
}
