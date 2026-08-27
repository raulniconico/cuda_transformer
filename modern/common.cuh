// common.cuh -- shared utilities for the modern CUDA Transformer.
#pragma once
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>

#define CUDA_CHECK(expr)                                                      \
  do {                                                                        \
    cudaError_t _e = (expr);                                                  \
    if (_e != cudaSuccess) {                                                   \
      fprintf(stderr, "CUDA error %s at %s:%d -> %s\n", cudaGetErrorName(_e),  \
              __FILE__, __LINE__, cudaGetErrorString(_e));                     \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  } while (0)

#define CUDA_LAST() CUDA_CHECK(cudaGetLastError())

static inline int cdiv(int a, int b) { return (a + b - 1) / b; }

// ---------------------------------------------------------------------------
// Warp / block reductions.
//
// Algorithm: butterfly (XOR) shuffle reduction.  Every lane exchanges its
// partial value with the lane whose id differs in exactly one bit, so after
// log2(32) = 5 rounds every lane in the warp holds the full reduction.  This
// uses the register file only -- no shared memory, no __syncthreads().
// Reference: NVIDIA, "Faster Parallel Reductions on Kepler" (2014);
//            Harris, "Optimizing Parallel Reduction in CUDA" (2007).
// ---------------------------------------------------------------------------
__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffff, v, off);
  return v;
}
__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, off));
  return v;
}

// Two-stage block reduction: reduce inside each warp with shuffles, stage the
// 32 warp results in shared memory, then let warp 0 reduce those.  Cost is
// log2(32) + log2(#warps) steps instead of log2(blockDim) shared-memory rounds.
template <bool IS_MAX>
__device__ __forceinline__ float block_reduce(float v, float *smem) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const int nwarps = (blockDim.x + 31) >> 5;
  v = IS_MAX ? warp_reduce_max(v) : warp_reduce_sum(v);
  if (lane == 0) smem[wid] = v;
  __syncthreads();
  v = (threadIdx.x < nwarps) ? smem[lane] : (IS_MAX ? -INFINITY : 0.0f);
  if (wid == 0) v = IS_MAX ? warp_reduce_max(v) : warp_reduce_sum(v);
  if (threadIdx.x == 0) smem[32] = v;
  __syncthreads();
  v = smem[32];
  __syncthreads();  // all lanes have read the result before smem is reused
  return v;
}

// ---------------------------------------------------------------------------
// Vectorised access helpers.
//
// A float4 load is a single 128-bit LDG.E.128 instruction: one instruction and
// one memory transaction move four floats instead of four of each.  On every
// architecture since Kepler this is the difference between saturating the
// memory pipe and issuing four times as many instructions to move the same
// bytes, and it is why the modern kernels here insist on 4-element alignment
// of the fast paths.
// Reference: NVIDIA Developer Blog, "CUDA Pro Tip: Increase Performance with
// Vectorized Memory Access" (Luitjens, 2013).
// ---------------------------------------------------------------------------
#define FLOAT4(ptr) (*reinterpret_cast<float4 *>(&(ptr)))
#define CFLOAT4(ptr) (*reinterpret_cast<const float4 *>(&(ptr)))

__device__ __forceinline__ float silu(float x) {
  return x / (1.0f + __expf(-x));
}

// Bounds- and alignment-guarded 128-bit load.  A float4 load traps with
// "misaligned address" unless the address is 16-byte aligned, which a row
// pointer into a matrix with a K that is not a multiple of 4 is not.  This
// helper takes the vector path only when the whole quad is in range *and* the
// address is aligned, and falls back to four predicated scalar loads
// otherwise -- so the fast path is used for the (aligned, padded) shapes a
// Transformer actually has, without giving up correctness on ragged ones.
__device__ __forceinline__ float4 ldg4(const float *row, long i, long n) {
  const float *p = row + i;
  if (i + 3 < n && ((reinterpret_cast<uintptr_t>(p) & 15) == 0))
    return *reinterpret_cast<const float4 *>(p);
  float4 v;
  v.x = (i + 0 < n) ? p[0] : 0.f;
  v.y = (i + 1 < n) ? p[1] : 0.f;
  v.z = (i + 2 < n) ? p[2] : 0.f;
  v.w = (i + 3 < n) ? p[3] : 0.f;
  return v;
}
