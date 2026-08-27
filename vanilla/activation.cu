// activation.cu -- pointwise activations for the position-wise FFN.
#include "kernels.cuh"

// ===========================================================================
// relu_kernel
// ---------------------------------------------------------------------------
// max(0, x), applied in a grid-stride loop.  This is the activation actually
// used by the original Transformer: FFN(x) = max(0, x W1 + b1) W2 + b2
// (Vaswani et al. 2017, eq. 2).  Purely memory-bound: 1 flop per 4-byte load
// and 4-byte store, so the only thing that matters is that the accesses are
// coalesced, which the flat indexing guarantees.
// ===========================================================================
__global__ void relu_kernel(float *__restrict__ x, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += gridDim.x * blockDim.x)
    x[i] = fmaxf(x[i], 0.f);
}

// ===========================================================================
// gelu_kernel
// ---------------------------------------------------------------------------
// Gaussian Error Linear Unit, tanh approximation:
//
//   GELU(x) = 0.5 * x * (1 + tanh( sqrt(2/pi) * (x + 0.044715 x^3) ))
//
// GELU is x * Phi(x), i.e. the input scaled by the probability that a standard
// normal is below it -- a smooth, non-monotone gate.  The exact form needs
// erf(); the tanh form above is the approximation given in the original paper
// and is what GPT/BERT ship, accurate to ~1e-3 and a good deal cheaper on a
// GPU (tanhf maps to a short sequence of fast-math instructions, erff does
// not).  Included here because it is the drop-in the vanilla FFN is usually
// upgraded to, and it is the direct ancestor of the SwiGLU gate used in the
// modern/ implementation.
//
// Reference: Hendrycks & Gimpel, "Gaussian Error Linear Units (GELUs)",
// arXiv:1606.08415.
// ===========================================================================
__global__ void gelu_kernel(float *__restrict__ x, int n) {
  const float k0 = 0.7978845608028654f;  // sqrt(2/pi)
  const float k1 = 0.044715f;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += gridDim.x * blockDim.x) {
    float v = x[i];
    x[i] = 0.5f * v * (1.f + tanhf(k0 * (v + k1 * v * v * v)));
  }
}

void launch_relu(float *x, int n, cudaStream_t s) {
  int blk = 256, grd = min(cdiv(n, blk), 4096);
  relu_kernel<<<grd, blk, 0, s>>>(x, n);
  CUDA_LAST();
}
void launch_gelu(float *x, int n, cudaStream_t s) {
  int blk = 256, grd = min(cdiv(n, blk), 4096);
  gelu_kernel<<<grd, blk, 0, s>>>(x, n);
  CUDA_LAST();
}
