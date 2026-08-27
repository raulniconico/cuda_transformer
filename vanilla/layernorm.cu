// layernorm.cu -- Layer Normalization.
#include "kernels.cuh"

// ===========================================================================
// layernorm_kernel
// ---------------------------------------------------------------------------
// Math (Ba, Kiros & Hinton, "Layer Normalization", arXiv:1607.06450):
//
//     mu    = (1/C) * sum_j x_j
//     sigma2= (1/C) * sum_j (x_j - mu)^2
//     y_j   = gamma_j * (x_j - mu) / sqrt(sigma2 + eps) + beta_j
//
// The statistics are taken over the *feature* axis of a single token, so rows
// are independent: one thread block per row, threads strided over columns.
//
// Algorithm: two-pass parallel reduction.
//   pass 1: each thread sums its strided slice, then a block reduction
//           (warp shuffles + one shared-memory stage) turns the per-thread
//           partials into mu.
//   pass 2: same shape of reduction on (x - mu)^2 to get sigma2.
//   pass 3: a normalize-and-affine map, no reduction.
//
// Two passes are used rather than the one-pass "sum of x and sum of x^2"
// trick because sigma2 = E[x^2] - E[x]^2 catastrophically cancels when the
// mean is large relative to the spread; recomputing the deviations costs one
// extra read of a row that is already resident in L1/L2 and is numerically
// safe.  (Welford's streaming algorithm would also work and is what the
// modern/ folder's RMSNorm-free variants use for training statistics; for a
// single-row forward pass the two-pass form is simpler and just as accurate.)
//
// x is re-read from global memory in pass 2/3 instead of being cached in
// registers so that the kernel works for any hidden size without a compile-time
// bound on cols/blockDim; the row is small and hot in cache.
//
// References: Ba et al. 2016 (arXiv:1607.06450); Vaswani et al. 2017 sec. 3.1
// (post-norm placement); Chan, Golub & LeVeque (1983) on two-pass variance.
// ===========================================================================
__global__ void layernorm_kernel(const float *__restrict__ x,
                                 const float *__restrict__ gamma,
                                 const float *__restrict__ beta,
                                 float *__restrict__ y, int cols, float eps) {
  extern __shared__ float smem[];
  const long base = (long)blockIdx.x * cols;

  float s = 0.f;
  for (int j = threadIdx.x; j < cols; j += blockDim.x) s += x[base + j];
  const float mu = block_reduce<false>(s, smem) / cols;

  float v = 0.f;
  for (int j = threadIdx.x; j < cols; j += blockDim.x) {
    float d = x[base + j] - mu;
    v += d * d;
  }
  const float rstd = rsqrtf(block_reduce<false>(v, smem) / cols + eps);

  for (int j = threadIdx.x; j < cols; j += blockDim.x)
    y[base + j] = (x[base + j] - mu) * rstd * gamma[j] + beta[j];
}

void launch_layernorm(const float *x, const float *gamma, const float *beta,
                      float *y, int rows, int cols, float eps, cudaStream_t s) {
  int blk = min(1024, max(32, cdiv(cols, 32) * 32));
  layernorm_kernel<<<rows, blk, 34 * sizeof(float), s>>>(x, gamma, beta, y,
                                                         cols, eps);
  CUDA_LAST();
}
