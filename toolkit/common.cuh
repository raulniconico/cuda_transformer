// common.cuh -- shared utilities for the CUDA-toolkit Transformer.
//
// The difference from ../modern/common.cuh is deliberate: the hand-rolled
// butterfly-shuffle reductions are gone.  Every reduction here goes through
// CUB (cub::BlockReduce / cub::WarpReduce), which is the block-level library
// that ships inside the CUDA Toolkit and is what CUTLASS, Thrust and cuDNN are
// themselves built on.  CUB specialises its reduction at compile time for the
// block size *and* the architecture (it picks between shuffle-only, shared
// memory, and the `redux.sync` hardware instruction on sm_80+), so the same
// source gets the best available primitive on whatever GPU it is compiled for.
// Reference: NVIDIA, CUB documentation, "Device-wide, block-wide and warp-wide
// primitives"; Merrill & Garland, "Single-pass Parallel Prefix Scan with
// Decoupled Look-back" (NVIDIA Tech Report NVR-2016-002).
#pragma once
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <curand.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>

#define CUDA_CHECK(expr)                                                       \
  do {                                                                         \
    cudaError_t _e = (expr);                                                   \
    if (_e != cudaSuccess) {                                                    \
      fprintf(stderr, "CUDA error %s at %s:%d -> %s\n", cudaGetErrorName(_e),   \
              __FILE__, __LINE__, cudaGetErrorString(_e));                      \
      exit(EXIT_FAILURE);                                                       \
    }                                                                           \
  } while (0)

#define CUDA_LAST() CUDA_CHECK(cudaGetLastError())

#define CUBLAS_CHECK(expr)                                                     \
  do {                                                                         \
    cublasStatus_t _s = (expr);                                                \
    if (_s != CUBLAS_STATUS_SUCCESS) {                                          \
      fprintf(stderr, "cuBLAS error %d (%s) at %s:%d\n", (int)_s,               \
              cublasGetStatusName(_s), __FILE__, __LINE__);                     \
      exit(EXIT_FAILURE);                                                       \
    }                                                                           \
  } while (0)

#define CURAND_CHECK(expr)                                                     \
  do {                                                                         \
    curandStatus_t _s = (expr);                                                \
    if (_s != CURAND_STATUS_SUCCESS) {                                          \
      fprintf(stderr, "cuRAND error %d at %s:%d\n", (int)_s, __FILE__,          \
              __LINE__);                                                        \
      exit(EXIT_FAILURE);                                                       \
    }                                                                           \
  } while (0)

static inline int cdiv(int a, int b) { return (a + b - 1) / b; }

__device__ __forceinline__ float silu(float x) {
  return x / (1.0f + __expf(-x));
}
