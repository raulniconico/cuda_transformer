// kernels.cuh -- launcher API for the modern CUDA Transformer.
// Each launcher is documented with its algorithm and reference at the point of
// definition in the corresponding .cu file.
#pragma once
#include "common.cuh"
#include <cuda_fp16.h>

// ------------------------------- gemm.cu -----------------------------------
// C[M,N] = alpha * A[M,K] * op(B) + bias,  row-major.
// trans_b=true  -> B is [N, K] (nn.Linear weight layout)   [the default path]
// trans_b=false -> B is [K, N]
// Register-blocked: 128x128 block tile, 8x8 per-thread micro-tile, float4 I/O.
void launch_sgemm(const float *A, const float *B, const float *bias, float *C,
                  int M, int N, int K, bool trans_b, float alpha,
                  cudaStream_t s = 0);

// Skinny GEMM (M small, e.g. 1 during decoding): one block per output element,
// reduction over K.  B is always [N, K].
void launch_gemv(const float *A, const float *B, const float *bias, float *C,
                 int M, int N, int K, cudaStream_t s = 0);

// Dispatches to launch_gemv for small M and launch_sgemm otherwise.
void launch_linear(const float *x, const float *W, const float *bias, float *y,
                   int rows, int out_f, int in_f, cudaStream_t s = 0);

// fp16 tensor-core GEMM (m16n16k16 wmma), B is [N, K], accumulate in fp32.
// Requires M, N, K multiples of 16.
void launch_hgemm_tc(const __half *A, const __half *B, const float *bias,
                     float *C, int M, int N, int K, cudaStream_t s = 0);
void launch_cast_to_half(const float *in, __half *out, int n,
                         cudaStream_t s = 0);
bool tc_shapes_ok(int M, int N, int K);

// ------------------------------- norm.cu -----------------------------------
// y = rmsnorm(x) * weight
void launch_rmsnorm(const float *x, const float *w, float *y, int rows,
                    int cols, float eps, cudaStream_t s = 0);
// Fused: residual += x ; y = rmsnorm(residual) * weight   (one HBM pass)
void launch_add_rmsnorm(float *residual, const float *x, const float *w,
                        float *y, int rows, int cols, float eps,
                        cudaStream_t s = 0);

// ----------------------------- attn_io.cu ----------------------------------
// Fused QKV split + RoPE + KV-cache write.
//   qkv     : [B, T, (H + 2*Hkv) * D]      (output of the fused QKV GEMM)
//   q_out   : [B, H, T, D]                 (RoPE applied)
//   k_cache : [B, Hkv, T_max, D]           (RoPE applied, written at pos0+t)
//   v_cache : [B, Hkv, T_max, D]
void launch_qkv_rope_cache(const float *qkv, float *q_out, float *k_cache,
                           float *v_cache, int B, int T, int H, int Hkv, int D,
                           int T_max, int pos0, float theta,
                           cudaStream_t s = 0);

// --------------------------- flash_attn.cu ---------------------------------
// FlashAttention-style prefill: online softmax, score matrix never
// materialised.  q [B,H,T,D]; k/v are the cache [B,Hkv,T_max,D]; causal.
void launch_flash_prefill(const float *q, const float *k_cache,
                          const float *v_cache, float *out, int B, int H,
                          int Hkv, int T, int T_max, int D, int pos0,
                          cudaStream_t s = 0);
// Single-query decode over a KV cache of length `ctx` (flash-decoding style).
void launch_flash_decode(const float *q, const float *k_cache,
                         const float *v_cache, float *out, int B, int H,
                         int Hkv, int ctx, int T_max, int D,
                         cudaStream_t s = 0);

// ------------------------------ swiglu.cu ----------------------------------
// in [rows, 2*d_ff] holding [gate | up] -> out[rows, d_ff] = silu(gate) * up
void launch_swiglu(const float *in, float *out, int rows, int d_ff,
                   cudaStream_t s = 0);

// ----------------------------- sampling.cu ---------------------------------
void launch_argmax_rows(const float *logits, int *out, int rows, int cols,
                        cudaStream_t s = 0);
// Top-k with temperature: writes the k largest (softmaxed) probabilities and
// their vocabulary indices for each row.
void launch_topk_softmax(const float *logits, float *probs, int *idx, int rows,
                         int cols, int k, float temperature,
                         cudaStream_t s = 0);

// ------------------------------ embed.cu -----------------------------------
void launch_embedding(const int *ids, const float *table, float *out, int ntok,
                      int d_model, cudaStream_t s = 0);
void launch_merge_heads(const float *in, float *out, int B, int T, int H, int D,
                        cudaStream_t s = 0);
