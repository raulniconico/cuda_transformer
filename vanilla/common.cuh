// common.cuh -- shared utilities for the vanilla CUDA Transformer.
#pragma once
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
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
