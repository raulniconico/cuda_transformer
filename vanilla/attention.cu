// attention.cu -- scaled dot-product multi-head attention (unfused).
#include "kernels.cuh"

// ===========================================================================
// multi_head_attention
// ---------------------------------------------------------------------------
// This is not a kernel but the composition that *defines* the vanilla
// attention data path.  Given Q, K, V already laid out as [B, H, T, D] it
// computes, per (batch, head),
//
//     Attention(Q, K, V) = softmax( Q K^T / sqrt(d_k) ) V
//
// in three kernel launches:
//
//   1. launch_gemm(trans_b = true, alpha = 1/sqrt(D))
//        S = Q K^T * 1/sqrt(D)          [B*H, Tq, Tk]
//      K is stored [Tk, D], so "K^T" is just the trans_b path of the tiled
//      GEMM -- no explicit transpose kernel is needed.  The 1/sqrt(d_k) factor
//      is fused into the GEMM epilogue.  Its purpose (Vaswani et al. 2017,
//      sec. 3.2.1, footnote 4): for unit-variance q, k the dot product over d_k
//      terms has variance d_k, and without the rescale the softmax saturates
//      into a one-hot with vanishing gradients as d_k grows.
//
//   2. launch_masked_softmax(S)         row-wise, in place
//      Safe softmax with the causal / padding mask folded in (see softmax.cu).
//
//   3. launch_gemm(trans_b = false)
//        O = S V                        [B*H, Tq, D]
//
// The batch axis of the GEMM is B*H: every (batch, head) pair is an
// independent matrix product sharing nothing, which is exactly what the
// blockIdx.z batching in gemm.cu provides.
//
// The defining cost of this formulation is step 1/2: the full [B, H, Tq, Tk]
// score matrix is written to HBM, read back by the softmax, written again, and
// read again by step 3.  That is O(T^2) *memory*, and it is what makes the
// vanilla model run out of memory long before it runs out of compute.  The
// modern/ folder removes it entirely by tiling and never materialising S
// (FlashAttention).  Keeping the three launches separate here is the point of
// this folder: it is the honest, readable, textbook data path.
//
// References: Vaswani et al. 2017, sec. 3.2.1-3.2.2; Dao et al.,
// "FlashAttention", NeurIPS 2022 (for what this costs and how it is fixed).
// ===========================================================================
void multi_head_attention(const float *q, const float *k, const float *v,
                          float *out, float *scores, int B, int H, int Tq,
                          int Tk, int D, bool causal, int valid_k,
                          cudaStream_t s) {
  const int bh = B * H;
  const float scale = 1.0f / sqrtf((float)D);

  // S = Q K^T / sqrt(D)
  launch_gemm(q, k, nullptr, scores, bh, Tq, Tk, D,
              /*strideA=*/(long)Tq * D, /*strideB=*/(long)Tk * D,
              /*strideC=*/(long)Tq * Tk, /*trans_b=*/true, scale, s);

  // P = softmax(S) with causal / padding masking
  launch_masked_softmax(scores, bh, Tq, Tk, causal, valid_k, s);

  // O = P V
  launch_gemm(scores, v, nullptr, out, bh, Tq, D, Tk,
              /*strideA=*/(long)Tq * Tk, /*strideB=*/(long)Tk * D,
              /*strideC=*/(long)Tq * D, /*trans_b=*/false, 1.0f, s);
}
