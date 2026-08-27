// kernels.cuh -- host-side launcher declarations for every CUDA kernel used by
// the vanilla Transformer.  Every launcher is documented (algorithm + paper
// reference) next to its definition in the corresponding .cu file.
#pragma once
#include "common.cuh"

// ------------------------------ gemm.cu ------------------------------------
// Batched, tiled GEMM:  C[b] = alpha * op(A[b]) * op(B[b]) + bias  (row-major)
//   A: [batch, M, K]   B: [batch, K, N] (or [batch, N, K] when trans_b)
//   C: [batch, M, N]   bias: [N] or nullptr
// Strides are given in elements; pass 0 to broadcast a matrix over the batch
// (used to share one weight matrix across all sequences).
void launch_gemm(const float *A, const float *B, const float *bias, float *C,
                 int batch, int M, int N, int K, long strideA, long strideB,
                 long strideC, bool trans_b, float alpha, cudaStream_t s = 0);

// Reference (deliberately slow) GEMM: one thread per output element.
void launch_gemm_naive(const float *A, const float *B, const float *bias,
                       float *C, int M, int N, int K, cudaStream_t s = 0);

// --------------------------- elementwise.cu --------------------------------
void launch_add_residual(float *x, const float *res, int n, cudaStream_t s = 0);
void launch_split_heads(const float *in, float *out, int B, int T, int H, int D,
                        cudaStream_t s = 0);
void launch_merge_heads(const float *in, float *out, int B, int T, int H, int D,
                        cudaStream_t s = 0);

// ---------------------------- layernorm.cu ---------------------------------
void launch_layernorm(const float *x, const float *gamma, const float *beta,
                      float *y, int rows, int cols, float eps,
                      cudaStream_t s = 0);

// ---------------------------- activation.cu --------------------------------
void launch_relu(float *x, int n, cudaStream_t s = 0);
void launch_gelu(float *x, int n, cudaStream_t s = 0);

// ----------------------------- softmax.cu ----------------------------------
// Row-wise softmax over `cols`, with optional additive mask.
//   mask == nullptr                       -> no masking
//   causal == true                        -> lower-triangular causal mask
//   key_len < cols                        -> padding mask (keys >= key_len)
void launch_softmax(float *x, int rows, int cols, cudaStream_t s = 0);
void launch_masked_softmax(float *scores, int batch_heads, int q_len, int k_len,
                           bool causal, int valid_k, cudaStream_t s = 0);

// ---------------------------- embedding.cu ---------------------------------
void launch_embedding(const int *ids, const float *table, float *out, int ntok,
                      int d_model, float scale, cudaStream_t s = 0);
void launch_add_sinusoidal_pe(float *x, int B, int T, int d_model, int offset,
                              cudaStream_t s = 0);

// ---------------------------- attention.cu ---------------------------------
// Fused scale-mask-softmax is reused from softmax.cu; attention.cu wires the
// two batched GEMMs together and owns the scratch layout.
void multi_head_attention(const float *q, const float *k, const float *v,
                          float *out, float *scratch_scores, int B, int H,
                          int Tq, int Tk, int D, bool causal, int valid_k,
                          cudaStream_t s = 0);

// ----------------------------- sampling ------------------------------------
void launch_argmax_rows(const float *logits, int *out, int rows, int cols,
                        cudaStream_t s = 0);
