// swiglu.cu -- the fused SwiGLU feed-forward activation.
#include "kernels.cuh"

// ===========================================================================
// swiglu_kernel
// ---------------------------------------------------------------------------
// Math (Shazeer, "GLU Variants Improve Transformer", arXiv:2002.05202):
//
//     FFN_SwiGLU(x) = ( SiLU(x W_gate) * (x W_up) ) W_down
//     SiLU(z)       = z * sigmoid(z) = z / (1 + e^-z)
//
// The FFN of the original Transformer is a single nonlinearity, ReLU(xW1)W2.
// A *gated* linear unit instead computes two projections and lets one gate the
// other elementwise.  Shazeer's ablation found SwiGLU the best of the GLU
// variants at equal parameter count; every LLaMA-family model uses it, with
// d_ff shrunk to (2/3) of the ungated width so the parameter count matches.
//
// The kernel implements only the elementwise part -- the gate and up
// projections are one *fused* GEMM producing [gate | up] side by side in a
// single [rows, 2*d_ff] buffer.  That fusion matters twice over: one kernel
// launch instead of two, and the activation x is read from HBM once instead of
// twice.  This kernel then consumes the concatenated buffer and writes
// [rows, d_ff].
//
// Algorithm: pure elementwise, one thread per 4 outputs, float4 in / float4
// out, grid-stride so any shape is covered.  Arithmetic intensity is ~1 flop
// per byte, so it is bandwidth-bound by construction -- which is exactly why
// the gate/up fusion (a third fewer bytes moved) is the optimisation that
// counts here, not anything inside the loop.
//
// SiLU uses __expf (the hardware fast exponential, ~2 ULP): the activation
// feeds a GEMM whose own rounding is larger, so the extra accuracy of expf()
// would be paid for and thrown away.
//
// References:
//   - Shazeer, arXiv:2002.05202.
//   - Elfwing et al., "Sigmoid-Weighted Linear Units", Neural Networks 2018
//     (SiLU/swish).
//   - Touvron et al., "LLaMA", arXiv:2302.13971 (SwiGLU with 2/3 * 4d width).
// ===========================================================================
__global__ void swiglu_kernel(const float *__restrict__ in,
                              float *__restrict__ out, int d_ff) {
  const int r = blockIdx.y;
  const float *g = in + (long)r * 2 * d_ff;      // gate half
  const float *u = g + d_ff;                     // up half
  float *o = out + (long)r * d_ff;
  for (int c = (blockIdx.x * blockDim.x + threadIdx.x) * 4; c < d_ff;
       c += gridDim.x * blockDim.x * 4) {
    const bool vec = (c + 3 < d_ff) &&
                     ((reinterpret_cast<uintptr_t>(g + c) & 15) == 0) &&
                     ((reinterpret_cast<uintptr_t>(u + c) & 15) == 0) &&
                     ((reinterpret_cast<uintptr_t>(o + c) & 15) == 0);
    if (vec) {
      float4 gv = CFLOAT4(g[c]), uv = CFLOAT4(u[c]), ov;
      ov.x = silu(gv.x) * uv.x; ov.y = silu(gv.y) * uv.y;
      ov.z = silu(gv.z) * uv.z; ov.w = silu(gv.w) * uv.w;
      FLOAT4(o[c]) = ov;
    } else {
      for (int j = c; j < d_ff && j < c + 4; ++j) o[j] = silu(g[j]) * u[j];
    }
  }
}

void launch_swiglu(const float *in, float *out, int rows, int d_ff,
                   cudaStream_t s) {
  const int blk = 256;
  dim3 grd(min(cdiv(cdiv(d_ff, 4), blk), 64), rows);
  swiglu_kernel<<<grd, blk, 0, s>>>(in, out, d_ff);
  CUDA_LAST();
}
