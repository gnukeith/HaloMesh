#pragma once
// CPU shim so the shipped HIP source can be type-checked without a HIP build.
// Device builtins become stubs; nothing here is ever executed.
#include <cmath>
#include <cstdint>
#include <cstring>
#include <hip/hip_runtime.h>

#define __HIPCC__ 1
#define __device__
#define __global__
#define __host__
#define __forceinline__ inline
#define __shared__
#define __launch_bounds__(x)

using std::isfinite;
using std::isnan;
using std::fabsf;
using std::fmaxf;
using std::fminf;
using std::sqrtf;
using std::expf;
using std::log2f;
using std::fmaf;

struct uint2 { unsigned x, y; };
struct ushort2 { unsigned short x, y; };
enum { __HIP_MEMORY_SCOPE_AGENT = 1 };
template <class T> inline T hm_shim_atomic_load(const T *p, int, int) { return *p; }
template <class T> inline T hm_shim_atomic_fetch_add(T *p, T v, int, int) { T o = *p; *p += v; return o; }
#define __hip_atomic_load hm_shim_atomic_load
#define __hip_atomic_fetch_add hm_shim_atomic_fetch_add
inline bool __any(bool v) { return v; }
inline bool __all(bool v) { return v; }

template <class T> inline T __shfl(T v, int, int) { return v; }
template <class T> inline T __shfl_xor(T v, int, int) { return v; }
template <class T> inline T __shfl_down(T v, unsigned, int) { return v; }
template <class T> inline T __shfl_up(T v, unsigned, int) { return v; }

struct ShimDim { unsigned x = 0, y = 0, z = 0; };
extern ShimDim threadIdx, blockIdx, blockDim, gridDim;
enum { __CLK_LOCAL_MEM_FENCE = 1 };

inline void __syncthreads() {}
inline void __work_group_barrier(int) {}
inline unsigned atomicOr(unsigned *p, unsigned v) { unsigned o = *p; *p |= v; return o; }
inline unsigned atomicExch(unsigned *p, unsigned v) { unsigned o = *p; *p = v; return o; }
inline unsigned atomicCAS(unsigned *p, unsigned c, unsigned v) { unsigned o = *p; if (o == c) *p = v; return o; }
inline unsigned atomicAdd(unsigned *p, unsigned v) { unsigned o = *p; *p += v; return o; }

template <class T> inline T min(T a, T b) { return a < b ? a : b; }
template <class T> inline T max(T a, T b) { return a > b ? a : b; }

// Device intrinsics used by the shipped source, mapped to stubs.
template <class A, class B, class C> inline C hm_shim_wmma(A, B, C c) { return c; }
template <class A, class B, class C> inline C hm_shim_fdot2(A, B, C c, bool) { return c; }
inline void hm_shim_sched_barrier(unsigned) {}
inline void hm_shim_wave_barrier() {}
inline unsigned hm_shim_update_dpp(unsigned, unsigned u, int, int, int, bool) { return u; }
inline unsigned hm_shim_ds_swizzle(unsigned u, int) { return u; }
inline unsigned hm_shim_permlane16(unsigned, unsigned u, unsigned, unsigned, bool, bool) { return u; }
inline unsigned hm_shim_permlanex16(unsigned, unsigned u, unsigned, unsigned, bool, bool) { return u; }
inline unsigned hm_shim_perm(unsigned, unsigned, unsigned) { return 0; }
template <class T> inline T hm_shim_nt_load(const T *p) { return *p; }
inline void *hm_shim_buffer_rsrc(void *p, unsigned, unsigned, unsigned) { return p; }
inline uint4 hm_shim_b128(void *, unsigned, unsigned, unsigned) { return {}; }
inline uint64_t hm_shim_b64(void *, unsigned, unsigned, unsigned) { return 0; }
inline unsigned hm_shim_b32(void *, unsigned, unsigned, unsigned) { return 0; }

#define __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32 hm_shim_wmma
#define __builtin_amdgcn_fdot2 hm_shim_fdot2
#define __builtin_amdgcn_sched_barrier hm_shim_sched_barrier
#define __builtin_amdgcn_wave_barrier hm_shim_wave_barrier
#define __builtin_amdgcn_update_dpp hm_shim_update_dpp
#define __builtin_amdgcn_ds_swizzle hm_shim_ds_swizzle
#define __builtin_amdgcn_permlane16 hm_shim_permlane16
#define __builtin_amdgcn_permlanex16 hm_shim_permlanex16
#define __builtin_amdgcn_perm hm_shim_perm
#define __builtin_nontemporal_load hm_shim_nt_load
#define __builtin_amdgcn_make_buffer_rsrc hm_shim_buffer_rsrc
#define __builtin_amdgcn_raw_buffer_load_b128 hm_shim_b128
#define __builtin_amdgcn_raw_buffer_load_b64 hm_shim_b64
#define __builtin_amdgcn_raw_buffer_load_b32 hm_shim_b32
