// norm.cu -- RMSNorm, plain and fused with the residual add.
#include "kernels.cuh"

// ===========================================================================
// rmsnorm_kernel<FUSE_RESIDUAL>
// ---------------------------------------------------------------------------
// Math (Zhang & Sennrich, "Root Mean Square Layer Normalization", NeurIPS 2019):
//
//     y_j = x_j / sqrt( (1/C) * sum_i x_i^2 + eps ) * w_j
//
// RMSNorm drops both the mean subtraction and the bias of LayerNorm.  The
// empirical finding of that paper is that the re-centring contributes almost
// nothing to LayerNorm's benefit -- the re-scaling does all the work -- so
// removing it costs no quality and saves one full reduction pass plus a
// tensor.  Every current LLM (LLaMA, Mistral, Qwen, Gemma) uses it.
//
// Algorithm: one thread block per row.
//   * each thread accumulates the sum of squares over a float4-strided slice
//     of the row (one 128-bit load per 4 elements);
//   * one block reduction (warp shuffles + a single shared-memory stage)
//     yields the row's sum of squares;
//   * a second pass rescales and applies the learned gain w.
// Only *one* reduction is needed, against LayerNorm's two.
//
// FUSE_RESIDUAL folds the residual stream update into the same kernel:
//
//     residual <- residual + x          (the "Add" of Add & Norm)
//     y        <- rmsnorm(residual) * w
//
// Every Transformer block does exactly this twice.  Unfused it costs two
// kernel launches and moves the hidden state through HBM twice (read x, read
// residual, write residual; then read residual, write y).  Fused, the row is
// read once, kept in registers/L1 across both passes, and written twice.  This
// is the single most valuable "boring" fusion in an inference engine and is
// what vLLM ships as `fused_add_rms_norm`.
//
// Note the deliberate re-read of `residual` in the second pass rather than
// caching the row in registers: it keeps the kernel valid for any hidden size
// without a compile-time bound, and the row is guaranteed hot in L1 because
// this block just wrote it.
//
// References:
//   - Zhang & Sennrich, arXiv:1910.07467.
//   - Touvron et al., "LLaMA", arXiv:2302.13971 (pre-norm + RMSNorm).
//   - Kwon et al., "Efficient Memory Management for LLM Serving with
//     PagedAttention", SOSP 2023 (vLLM; the fused add+norm kernel).
// ===========================================================================
template <bool FUSE_RESIDUAL>
__global__ void rmsnorm_kernel(float *__restrict__ residual,
                               const float *__restrict__ x,
                               const float *__restrict__ w,
                               float *__restrict__ y, int cols, float eps) {
  extern __shared__ float smem[];
  const long base = (long)blockIdx.x * cols;
  float *row = FUSE_RESIDUAL ? (residual + base) : nullptr;
  const float *src = FUSE_RESIDUAL ? row : (x + base);

  float ss = 0.f;
  const int c4 = cols & ~3;
  for (int j = threadIdx.x * 4; j < c4; j += blockDim.x * 4) {
    float4 v = CFLOAT4(src[j]);
    if (FUSE_RESIDUAL) {
      float4 a = CFLOAT4(x[base + j]);
      v.x += a.x; v.y += a.y; v.z += a.z; v.w += a.w;
      FLOAT4(row[j]) = v;                       // residual <- residual + x
    }
    ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
  }
  for (int j = c4 + threadIdx.x; j < cols; j += blockDim.x) {
    float v = src[j];
    if (FUSE_RESIDUAL) { v += x[base + j]; row[j] = v; }
    ss += v * v;
  }

  const float inv = rsqrtf(block_reduce<false>(ss, smem) / cols + eps);

  for (int j = threadIdx.x * 4; j < c4; j += blockDim.x * 4) {
    float4 v = CFLOAT4(src[j]), g = CFLOAT4(w[j]);
    v.x *= inv * g.x; v.y *= inv * g.y; v.z *= inv * g.z; v.w *= inv * g.w;
    FLOAT4(y[base + j]) = v;
  }
  for (int j = c4 + threadIdx.x; j < cols; j += blockDim.x)
    y[base + j] = src[j] * inv * w[j];
}

static int norm_block(int cols) {
  return min(1024, max(32, cdiv(cdiv(cols, 4), 32) * 32));
}

void launch_rmsnorm(const float *x, const float *w, float *y, int rows,
                    int cols, float eps, cudaStream_t s) {
  rmsnorm_kernel<false><<<rows, norm_block(cols), 34 * sizeof(float), s>>>(
      nullptr, x, w, y, cols, eps);
  CUDA_LAST();
}

void launch_add_rmsnorm(float *residual, const float *x, const float *w,
                        float *y, int rows, int cols, float eps,
                        cudaStream_t s) {
  rmsnorm_kernel<true><<<rows, norm_block(cols), 34 * sizeof(float), s>>>(
      residual, x, w, y, cols, eps);
  CUDA_LAST();
}
