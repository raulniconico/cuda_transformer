// softmax.cu -- numerically stable row softmax, with attention masking fused in.
#include "kernels.cuh"

// ===========================================================================
// softmax_kernel
// ---------------------------------------------------------------------------
// Math:  y_j = exp(x_j) / sum_i exp(x_i).
//
// Naively exponentiating overflows for x > ~88 in fp32 and underflows to a
// 0/0 for very negative rows.  The standard fix is the *safe softmax*: use the
// shift invariance of softmax to subtract the row maximum first,
//
//     y_j = exp(x_j - m) / sum_i exp(x_i - m),   m = max_i x_i,
//
// which leaves the largest exponent at exactly 1 and everything else in (0,1].
//
// Algorithm: one thread block per row, three passes over the row.
//   pass 1: block reduction for m (warp shuffles + shared stage).
//   pass 2: block reduction for l = sum exp(x - m); the exponentials are
//           written back in place so pass 3 does not recompute them.
//   pass 3: multiply through by 1/l.
// This is the classic "3-pass safe softmax".  The modern/ folder replaces it
// with the 1-pass *online* softmax fused into attention (FlashAttention);
// keeping the 3-pass version here is exactly what makes the vanilla model
// materialise the full T x T score matrix.
//
// Masking is folded into pass 1/2 so that no separate mask tensor has to be
// materialised or read:
//   * causal: query i may attend to key j only if j <= i + (k_len - q_len).
//     The offset makes the same kernel correct both for a full prefill
//     (q_len == k_len) and for incremental decoding (q_len == 1, k_len == cache
//     length), where the single query sees every cached key.
//   * padding: keys with index >= valid_k are dropped (valid_k <= 0 disables).
// Masked positions contribute exp(-inf) = 0 and are written as exact zeros,
// which is the same result as adding a -1e9 mask matrix but costs no memory.
//
// References: Vaswani et al. 2017, sec. 3.2.1 (scaled dot-product attention
// and the "illegal connections" mask); Goodfellow, Bengio & Courville, "Deep
// Learning", sec. 4.1 (numerically stable softmax); Milakov & Gimelshein,
// "Online normalizer calculation for softmax", arXiv:1805.02867 (the pass-count
// taxonomy this kernel sits at the top of).
// ===========================================================================
__global__ void softmax_kernel(float *__restrict__ x, int q_len, int cols,
                               bool causal, int valid_k) {
  extern __shared__ float smem[];
  const int row = blockIdx.x;              // flat index over batch*heads*q_len
  const int qi = row % q_len;              // query position inside the sequence
  const int offset = cols - q_len;         // key index of query 0's last key
  const long base = (long)row * cols;

  float m = -INFINITY;
  for (int j = threadIdx.x; j < cols; j += blockDim.x) {
    bool keep = (!causal || j <= qi + offset) && (valid_k <= 0 || j < valid_k);
    if (keep) m = fmaxf(m, x[base + j]);
  }
  m = block_reduce<true>(m, smem);

  float l = 0.f;
  for (int j = threadIdx.x; j < cols; j += blockDim.x) {
    bool keep = (!causal || j <= qi + offset) && (valid_k <= 0 || j < valid_k);
    float e = keep ? __expf(x[base + j] - m) : 0.f;
    x[base + j] = e;
    l += e;
  }
  l = block_reduce<false>(l, smem);
  const float inv = (l > 0.f) ? 1.f / l : 0.f;

  for (int j = threadIdx.x; j < cols; j += blockDim.x) x[base + j] *= inv;
}

static void softmax_dispatch(float *x, int rows, int q_len, int cols,
                             bool causal, int valid_k, cudaStream_t s) {
  int blk = min(1024, max(32, cdiv(cols, 32) * 32));
  softmax_kernel<<<rows, blk, 34 * sizeof(float), s>>>(x, q_len, cols, causal,
                                                       valid_k);
  CUDA_LAST();
}

void launch_softmax(float *x, int rows, int cols, cudaStream_t s) {
  softmax_dispatch(x, rows, 1, cols, false, 0, s);
}

void launch_masked_softmax(float *scores, int batch_heads, int q_len, int k_len,
                           bool causal, int valid_k, cudaStream_t s) {
  softmax_dispatch(scores, batch_heads * q_len, q_len, k_len, causal, valid_k, s);
}

// ===========================================================================
// argmax_rows_kernel
// ---------------------------------------------------------------------------
// Greedy decoding: the arg-max over the vocabulary axis of a logit row.
//
// Algorithm: a block reduction over (value, index) pairs.  Each thread scans a
// strided slice keeping its best pair, the pairs are reduced inside each warp
// with __shfl_xor_sync on both members (compare the values, carry the index),
// and warp results are combined through shared memory.  Ties resolve to the
// lowest index because the comparison is strict.
//
// Doing this on the GPU avoids copying a [rows, vocab] logit tensor back to the
// host once per generated token, which for a large vocabulary is the dominant
// cost of a naive greedy loop.
//
// Reference: Harris, "Optimizing Parallel Reduction in CUDA" (2007), extended
// to key-value pairs.
// ===========================================================================
__global__ void argmax_rows_kernel(const float *__restrict__ logits,
                                   int *__restrict__ out, int cols) {
  __shared__ float sval[32];
  __shared__ int sidx[32];
  const long base = (long)blockIdx.x * cols;
  float best = -INFINITY;
  int bi = 0;
  for (int j = threadIdx.x; j < cols; j += blockDim.x) {
    float v = logits[base + j];
    if (v > best) { best = v; bi = j; }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    float ov = __shfl_xor_sync(0xffffffff, best, off);
    int oi = __shfl_xor_sync(0xffffffff, bi, off);
    if (ov > best || (ov == best && oi < bi)) { best = ov; bi = oi; }
  }
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  const int nwarps = (blockDim.x + 31) >> 5;
  if (lane == 0) { sval[wid] = best; sidx[wid] = bi; }
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int w = 1; w < nwarps; ++w)
      if (sval[w] > sval[0] || (sval[w] == sval[0] && sidx[w] < sidx[0])) {
        sval[0] = sval[w]; sidx[0] = sidx[w];
      }
    out[blockIdx.x] = sidx[0];
  }
}

void launch_argmax_rows(const float *logits, int *out, int rows, int cols,
                        cudaStream_t s) {
  int blk = min(1024, max(32, cdiv(cols, 32) * 32));
  argmax_rows_kernel<<<rows, blk, 0, s>>>(logits, out, cols);
  CUDA_LAST();
}
