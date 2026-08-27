// norm.cu -- RMSNorm, plain and fused with the residual add, on CUB.
#include "kernels.cuh"
#include <cub/block/block_reduce.cuh>

// ===========================================================================
// rmsnorm_kernel<FUSE_RESIDUAL>
// ---------------------------------------------------------------------------
// Math is unchanged from ../modern/norm.cu (Zhang & Sennrich, NeurIPS 2019):
//
//     y_j = x_j / sqrt( (1/C) * sum_i x_i^2 + eps ) * w_j
//
// and so is the fusion: FUSE_RESIDUAL folds `residual += x` into the same
// kernel, so the row crosses HBM once instead of twice.
//
// What changed is the reduction.  ../modern implements a two-stage butterfly
// shuffle reduction by hand.  Here it is `cub::BlockReduce`, which is the same
// idea specialised at compile time for the block size and the target
// architecture: CUB selects among a raking shared-memory reduction, a
// shuffle-based one, and (sm_80+) the `redux.sync` instruction that performs a
// warp-wide integer/float reduction in hardware.  The hand-written version is
// locked to whichever of those the author picked; this one follows the
// hardware.  BLOCK_THREADS is a template parameter because that specialisation
// is what makes the choice possible -- hence the fixed 256-thread block and a
// grid-stride loop over the columns, rather than a block sized to the row.
//
// References:
//   - Zhang & Sennrich, arXiv:1910.07467.
//   - NVIDIA CUB, `cub::BlockReduce` (BLOCK_REDUCE_WARP_REDUCTIONS algorithm).
//   - Kwon et al., SOSP 2023 (vLLM's fused_add_rms_norm).
// ===========================================================================
static constexpr int kNormThreads = 256;

template <bool FUSE_RESIDUAL>
__global__ void rmsnorm_kernel(float *__restrict__ residual,
                               const float *__restrict__ x,
                               const float *__restrict__ w,
                               float *__restrict__ y, int cols, float eps) {
  using BlockReduce = cub::BlockReduce<float, kNormThreads>;
  __shared__ typename BlockReduce::TempStorage temp;
  __shared__ float inv_rms;

  const long base = (long)blockIdx.x * cols;
  float *row = FUSE_RESIDUAL ? (residual + base) : nullptr;
  const float *src = FUSE_RESIDUAL ? row : (x + base);

  float ss = 0.f;
  // 128-bit accesses need a 16-byte-aligned address.  The buffers themselves
  // come from cudaMalloc (256-byte aligned), so a row start is aligned exactly
  // when the row length is a multiple of 4 -- otherwise take the scalar path
  // for the whole row rather than mis-issuing an LDG.E.128.
  const int c4 = (cols & 3) ? 0 : cols;
  for (int j = threadIdx.x * 4; j < c4; j += kNormThreads * 4) {
    float4 v = CFLOAT4(src[j]);
    if (FUSE_RESIDUAL) {
      float4 a = CFLOAT4(x[base + j]);
      v.x += a.x; v.y += a.y; v.z += a.z; v.w += a.w;
      FLOAT4(row[j]) = v;                     // residual <- residual + x
    }
    ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
  }
  for (int j = c4 + threadIdx.x; j < cols; j += kNormThreads) {
    float v = src[j];
    if (FUSE_RESIDUAL) { v += x[base + j]; row[j] = v; }
    ss += v * v;
  }

  const float total = BlockReduce(temp).Sum(ss);   // result valid in thread 0
  if (threadIdx.x == 0) inv_rms = rsqrtf(total / cols + eps);
  __syncthreads();
  const float inv = inv_rms;

  for (int j = threadIdx.x * 4; j < c4; j += kNormThreads * 4) {
    float4 v = CFLOAT4(src[j]), g = CFLOAT4(w[j]);
    v.x *= inv * g.x; v.y *= inv * g.y; v.z *= inv * g.z; v.w *= inv * g.w;
    FLOAT4(y[base + j]) = v;
  }
  for (int j = c4 + threadIdx.x; j < cols; j += kNormThreads)
    y[base + j] = src[j] * inv * w[j];
}

void launch_rmsnorm(const float *x, const float *w, float *y, int rows,
                    int cols, float eps, cudaStream_t s) {
  rmsnorm_kernel<false><<<rows, kNormThreads, 0, s>>>(nullptr, x, w, y, cols, eps);
  CUDA_LAST();
}

void launch_add_rmsnorm(float *residual, const float *x, const float *w,
                        float *y, int rows, int cols, float eps,
                        cudaStream_t s) {
  rmsnorm_kernel<true><<<rows, kNormThreads, 0, s>>>(residual, x, w, y, cols, eps);
  CUDA_LAST();
}
