// blas.cuh -- the cuBLAS layer: every dense linear algebra operation of the
// model expressed as a library call instead of a hand-written kernel.
#pragma once
#include "common.cuh"
#include <cuda_fp16.h>

// Numerical mode for every GEMM in the model.
//
//   FP32  -- IEEE fp32 multiply-accumulate on the CUDA cores.  This is the
//            apples-to-apples comparison with ../modern's register-blocked
//            SGEMM: same inputs, same arithmetic, same result.
//   TF32  -- fp32 in and out, but the multiplies are done on the tensor cores
//            in TensorFloat-32 (10-bit mantissa, fp32 accumulate).  Free from
//            the caller's point of view: no cast, no separate weight copy, no
//            change to the model code -- one enum, and the GEMMs move to the
//            tensor cores.  (Ampere+; NVIDIA, "TensorFloat-32 in the A100 GPU".)
//   FP16  -- fp16 inputs, fp32 accumulate, fp32 output.  Needs an fp16 copy of
//            the weights and a cast of the activations, exactly like
//            ../modern's wmma path, but the kernel selection, the tiling and
//            the split-k decision are cuBLAS's problem rather than ours.
enum class Prec { FP32, TF32, FP16 };

const char *prec_name(Prec p);

struct Blas {
  cublasHandle_t h = nullptr;
  Prec prec = Prec::FP32;
  void *workspace = nullptr;      // cuBLAS scratch, sized once at init
  size_t workspace_bytes = 0;
};

void blas_init(Blas &b, Prec prec, cudaStream_t stream = 0);
void blas_destroy(Blas &b);
void blas_set_stream(Blas &b, cudaStream_t s);

// ---------------------------------------------------------------------------
// y[rows, out_f] = x[rows, in_f] @ W[out_f, in_f]^T          (row-major)
//
// `W` is the nn.Linear layout, so the GEMM is N-T in row-major terms.  cuBLAS
// is column-major, and a row-major [M,N] matrix is bit-identical to a
// column-major [N,M] one, so the call issued is
//     C_cm[out, rows] = op_T(W_cm[in, out]) * op_N(x_cm[in, rows])
// which is the same bytes as the row-major result -- no transposes are ever
// materialised.  Reference: cuBLAS docs, "Cublas and row-major storage".
//
// `Wh` is the fp16 copy of `W` (may be null unless prec == FP16); `xh` is a
// scratch buffer of at least rows*in_f halves used to stage the activations
// for the fp16 path.
// ---------------------------------------------------------------------------
void blas_linear(Blas &b, const float *x, const float *W, const __half *Wh,
                 __half *xh, float *y, int rows, int out_f, int in_f);

// Same, but always in fp32/TF32 (used for the LM head, whose weight is the
// embedding table, and for the tests).
void blas_linear_f32(Blas &b, const float *x, const float *W, float *y,
                     int rows, int out_f, int in_f);

// ---------------------------------------------------------------------------
// Batched attention GEMMs.  q is [B, H, T, D]; the KV cache is
// [B, Hkv, T_max, D]; scores is [B, H, T, ctx_stride].
//
// Grouped-query attention gives the H query heads a non-uniform mapping onto
// the Hkv cache heads, which a single strided-batched call cannot express (its
// strides are constant).  It *can* be expressed as B*Hkv calls of batch size
// H/Hkv with stride 0 on the K/V operand, because the query heads sharing a
// KV head are contiguous in memory -- which is 2 library calls per layer here,
// not 8.
// ---------------------------------------------------------------------------
void blas_attn_scores(Blas &b, const float *q, const float *k_cache,
                      float *scores, int B, int H, int Hkv, int T, int ctx,
                      int ctx_stride, int T_max, int D);
void blas_attn_apply(Blas &b, const float *probs, const float *v_cache,
                     float *out, int B, int H, int Hkv, int T, int ctx,
                     int ctx_stride, int T_max, int D);

// ---------------------------------------------------------------------------
// Decode (T = 1) takes the pointer-array form instead.
//
// With one query per sequence the two attention products are B*H independent
// mat-vecs of a few microseconds each, so what costs is the *number of calls*,
// not their size -- the strided form above needs one call per (batch, KV head)
// because grouped-query attention breaks the constant-stride assumption, and
// on this model that was ~45 us per decode step.  `cublasGemmBatchedEx` takes
// an explicit array of device pointers, which can express the GQA mapping
// exactly, so the whole thing collapses to one launch per product.
//
// The arrays are built once at model init (the base pointers never move) and
// the score rows are given the fixed stride `max_seq`, so the same arrays
// serve every context length and the decode graph can bake them in.
// ---------------------------------------------------------------------------
struct AttnPtrs {
  const void **a = nullptr;      // K (scores) or V (apply), one per (b, h)
  const void **b_ = nullptr;     // q (scores) or probs (apply)
  void **c = nullptr;            // scores or out
  int batch = 0;
};
void blas_attn_scores_batched(Blas &b, const AttnPtrs &p, int ctx,
                              int ctx_stride, int D);
void blas_attn_apply_batched(Blas &b, const AttnPtrs &p, int ctx,
                             int ctx_stride, int D);
