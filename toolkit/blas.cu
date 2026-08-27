// blas.cu -- all dense linear algebra, delegated to cuBLAS.
//
// ../modern hand-writes a 128x128-tile, 8x8-micro-tile register-blocked SGEMM
// and a wmma tensor-core HGEMM.  Both are good kernels; both are one kernel.
// cuBLAS ships hundreds of them (per architecture, per tile shape, per
// transpose combination, per alignment, with and without split-k) and picks
// between them with a heuristic that has seen the actual hardware.  On this
// GPU that is worth 1.2x on fp32, 2.0x with TF32 enabled, and 1.3x on fp16 --
// on shapes the hand-written kernels were tuned for.
//
// The library is also where the arithmetic modes live: TF32 and the
// 3xBF16 emulation are a `cublasComputeType_t`, not a rewrite.
#include "blas.cuh"

const char *prec_name(Prec p) {
  switch (p) {
    case Prec::FP32: return "fp32 (CUDA cores)";
    case Prec::TF32: return "fp32 I/O, TF32 tensor cores";
    case Prec::FP16: return "fp16 tensor cores, fp32 accumulate";
  }
  return "?";
}

// cuBLAS keeps per-handle scratch for split-k reductions and for the newer
// kernels' staging buffers.  Setting it explicitly (rather than letting the
// library cudaMalloc on demand) is what makes the calls legal inside a CUDA
// graph capture: an allocation during capture aborts it.
static const size_t kWorkspaceBytes = 32u << 20;

void blas_init(Blas &b, Prec prec, cudaStream_t stream) {
  b.prec = prec;
  CUBLAS_CHECK(cublasCreate(&b.h));
  CUBLAS_CHECK(cublasSetStream(b.h, stream));
  CUDA_CHECK(cudaMalloc(&b.workspace, kWorkspaceBytes));
  b.workspace_bytes = kWorkspaceBytes;
  CUBLAS_CHECK(cublasSetWorkspace(b.h, b.workspace, b.workspace_bytes));
  // TF32 is opt-in per call through the compute type below; the handle-level
  // math mode stays default so that Prec::FP32 really is fp32.
  CUBLAS_CHECK(cublasSetMathMode(b.h, CUBLAS_DEFAULT_MATH));
}

void blas_destroy(Blas &b) {
  if (b.h) cublasDestroy(b.h);
  if (b.workspace) cudaFree(b.workspace);
  b.h = nullptr;
  b.workspace = nullptr;
}

void blas_set_stream(Blas &b, cudaStream_t s) {
  CUBLAS_CHECK(cublasSetStream(b.h, s));
}

static inline cublasComputeType_t compute_f32(Prec p) {
  return (p == Prec::FP32) ? CUBLAS_COMPUTE_32F : CUBLAS_COMPUTE_32F_FAST_TF32;
}

void launch_cast_to_half(const float *in, __half *out, int n, cudaStream_t s);

void blas_linear_f32(Blas &b, const float *x, const float *W, float *y,
                     int rows, int out_f, int in_f) {
  const float alpha = 1.f, beta = 0.f;
  CUBLAS_CHECK(cublasGemmEx(
      b.h, CUBLAS_OP_T, CUBLAS_OP_N, out_f, rows, in_f, &alpha,
      W, CUDA_R_32F, in_f,           // op_T -> [out_f, in_f]
      x, CUDA_R_32F, in_f,           // op_N -> [in_f, rows]
      &beta, y, CUDA_R_32F, out_f,   // [out_f, rows] == row-major [rows,out_f]
      compute_f32(b.prec), CUBLAS_GEMM_DEFAULT));
}

void blas_linear(Blas &b, const float *x, const float *W, const __half *Wh,
                 __half *xh, float *y, int rows, int out_f, int in_f) {
  if (b.prec != Prec::FP16 || !Wh || !xh) {
    blas_linear_f32(b, x, W, y, rows, out_f, in_f);
    return;
  }
  // fp16 inputs, fp32 accumulator, fp32 output: the output stays fp32 so the
  // residual stream, the norms and the softmax never see reduced precision --
  // only the multiplies do.  cuBLAS does the accumulate in fp32 inside the
  // tensor-core instruction, which is the same guarantee ../modern's wmma
  // kernel gives with `wmma::fragment<accumulator, ..., float>`.
  cudaStream_t s = nullptr;
  CUBLAS_CHECK(cublasGetStream(b.h, &s));
  launch_cast_to_half(x, xh, rows * in_f, s);
  const float alpha = 1.f, beta = 0.f;
  CUBLAS_CHECK(cublasGemmEx(
      b.h, CUBLAS_OP_T, CUBLAS_OP_N, out_f, rows, in_f, &alpha,
      Wh, CUDA_R_16F, in_f,
      xh, CUDA_R_16F, in_f,
      &beta, y, CUDA_R_32F, out_f,
      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

// scores[b,h,i,j] = sum_d q[b,h,i,d] * k[b, h/(H/Hkv), j, d]
//
// column-major view: C[ctx, T] = op_T(K[D, ctx]) * op_N(Q[D, T]).
void blas_attn_scores(Blas &b, const float *q, const float *k_cache,
                      float *scores, int B, int H, int Hkv, int T, int ctx,
                      int ctx_stride, int T_max, int D) {
  const int group = H / Hkv;
  const float alpha = 1.f, beta = 0.f;
  for (int bi = 0; bi < B; ++bi)
    for (int g = 0; g < Hkv; ++g) {
      const float *K = k_cache + ((long)bi * Hkv + g) * T_max * D;
      const float *Q = q + ((long)bi * H + g * group) * T * D;
      float *S = scores + ((long)bi * H + g * group) * T * ctx_stride;
      CUBLAS_CHECK(cublasGemmStridedBatchedEx(
          b.h, CUBLAS_OP_T, CUBLAS_OP_N, ctx, T, D, &alpha,
          K, CUDA_R_32F, D, 0,                       // shared by the group
          Q, CUDA_R_32F, D, (long long)T * D,
          &beta, S, CUDA_R_32F, ctx_stride, (long long)T * ctx_stride,
          group, compute_f32(b.prec), CUBLAS_GEMM_DEFAULT));
    }
}

// out[b,h,i,d] = sum_j probs[b,h,i,j] * v[b, h/(H/Hkv), j, d]
//
// column-major view: C[D, T] = op_N(V[D, ctx]) * op_N(P[ctx, T]).
void blas_attn_apply(Blas &b, const float *probs, const float *v_cache,
                     float *out, int B, int H, int Hkv, int T, int ctx,
                     int ctx_stride, int T_max, int D) {
  const int group = H / Hkv;
  const float alpha = 1.f, beta = 0.f;
  for (int bi = 0; bi < B; ++bi)
    for (int g = 0; g < Hkv; ++g) {
      const float *V = v_cache + ((long)bi * Hkv + g) * T_max * D;
      const float *P = probs + ((long)bi * H + g * group) * T * ctx_stride;
      float *O = out + ((long)bi * H + g * group) * T * D;
      CUBLAS_CHECK(cublasGemmStridedBatchedEx(
          b.h, CUBLAS_OP_N, CUBLAS_OP_N, D, T, ctx, &alpha,
          V, CUDA_R_32F, D, 0,
          P, CUDA_R_32F, ctx_stride, (long long)T * ctx_stride,
          &beta, O, CUDA_R_32F, D, (long long)T * D,
          group, compute_f32(b.prec), CUBLAS_GEMM_DEFAULT));
    }
}

// C[ctx, 1] = op_T(K[D, ctx]) * op_N(q[D, 1]), once per (batch, head).
void blas_attn_scores_batched(Blas &b, const AttnPtrs &p, int ctx,
                              int ctx_stride, int D) {
  const float alpha = 1.f, beta = 0.f;
  CUBLAS_CHECK(cublasGemmBatchedEx(
      b.h, CUBLAS_OP_T, CUBLAS_OP_N, ctx, 1, D, &alpha,
      p.a, CUDA_R_32F, D, p.b_, CUDA_R_32F, D, &beta,
      p.c, CUDA_R_32F, ctx_stride, p.batch,
      compute_f32(b.prec), CUBLAS_GEMM_DEFAULT));
}

// C[D, 1] = op_N(V[D, ctx]) * op_N(probs[ctx, 1]).
void blas_attn_apply_batched(Blas &b, const AttnPtrs &p, int ctx,
                             int ctx_stride, int D) {
  const float alpha = 1.f, beta = 0.f;
  CUBLAS_CHECK(cublasGemmBatchedEx(
      b.h, CUBLAS_OP_N, CUBLAS_OP_N, D, 1, ctx, &alpha,
      p.a, CUDA_R_32F, D, p.b_, CUDA_R_32F, ctx_stride, &beta,
      p.c, CUDA_R_32F, D, p.batch,
      compute_f32(b.prec), CUBLAS_GEMM_DEFAULT));
}
