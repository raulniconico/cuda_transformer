// sampling.cu -- greedy and top-k sampling over the vocabulary logits.
#include "kernels.cuh"

// ===========================================================================
// argmax_rows_kernel -- greedy decoding
// ---------------------------------------------------------------------------
// Block reduction over (value, index) pairs: each thread scans a strided slice
// of the logit row keeping its best pair, warp-level butterfly shuffles reduce
// the pairs inside each warp (comparing values, carrying indices), and the
// per-warp winners are combined through shared memory.  Ties go to the lowest
// index.  Doing this on-device avoids copying a whole [rows, vocab] logit
// tensor to the host once per generated token.
// Reference: Harris, "Optimizing Parallel Reduction in CUDA" (2007).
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

// ===========================================================================
// topk_softmax_kernel -- nucleus-style top-k sampling, GPU side
// ---------------------------------------------------------------------------
// Greedy decoding is degenerate for real generation; production decoders
// truncate the distribution (top-k / top-p) and sample from what is left.
// This kernel does the GPU half: extract the k largest logits of each row and
// return their re-normalised, temperature-scaled probabilities, so the host
// only ever sees 2k numbers per token instead of a whole vocabulary row.
//
// Algorithm: **k rounds of thresholded block arg-max**, no sort.
//   Round r finds the largest (value, index) pair that is strictly "below" the
//   winner of round r-1 in the total order (value desc, index asc).  Carrying
//   the previous winner as a threshold makes each round an ordinary parallel
//   reduction with an extra predicate -- there is no need to mark, compact or
//   sort anything, and duplicated logit values are handled correctly because
//   the index is part of the order.
//   Cost: O(k * cols / threads) with k reductions.  For k <= 64 and a vocab in
//   the tens of thousands this is far cheaper than any full sort, and it is
//   why real engines use selection, not sorting, at this step.
//
// The k survivors are then softmaxed *among themselves* with temperature
//     p_i = exp((z_i - z_max)/T) / sum_j exp((z_j - z_max)/T),
// which is the standard top-k renormalisation; the host draws from that
// categorical distribution with its own RNG.
//
// References:
//   - Fan, Lewis & Dauphin, "Hierarchical Neural Story Generation", ACL 2018
//     (top-k sampling).
//   - Holtzman et al., "The Curious Case of Neural Text Degeneration",
//     ICLR 2020 (why truncation is needed at all).
// ===========================================================================
__global__ void topk_softmax_kernel(const float *__restrict__ logits,
                                    float *__restrict__ probs,
                                    int *__restrict__ idx, int cols, int k,
                                    float temperature) {
  extern __shared__ float sh[];
  float *sval = sh;                 // [32]
  int *sidx = (int *)(sval + 32);   // [32]
  float *kval = (float *)(sidx + 32);   // [k]

  const long base = (long)blockIdx.x * cols;
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  const int nwarps = (blockDim.x + 31) >> 5;

  float prev_v = INFINITY;
  int prev_i = -1;

  for (int r = 0; r < k; ++r) {
    float best = -INFINITY;
    int bi = -1;
    for (int j = threadIdx.x; j < cols; j += blockDim.x) {
      const float v = logits[base + j];
      // strictly below the previous winner in (value desc, index asc) order
      const bool below = (v < prev_v) || (v == prev_v && j > prev_i);
      if (below && (v > best || (v == best && j < bi))) { best = v; bi = j; }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      float ov = __shfl_xor_sync(0xffffffff, best, off);
      int oi = __shfl_xor_sync(0xffffffff, bi, off);
      if (ov > best || (ov == best && oi >= 0 && (bi < 0 || oi < bi))) {
        best = ov; bi = oi;
      }
    }
    if (lane == 0) { sval[wid] = best; sidx[wid] = bi; }
    __syncthreads();
    if (threadIdx.x == 0) {
      for (int w = 1; w < nwarps; ++w)
        if (sval[w] > sval[0] || (sval[w] == sval[0] && sidx[w] >= 0 &&
                                  (sidx[0] < 0 || sidx[w] < sidx[0]))) {
          sval[0] = sval[w]; sidx[0] = sidx[w];
        }
      kval[r] = sval[0];
      idx[(long)blockIdx.x * k + r] = sidx[0];
    }
    __syncthreads();
    prev_v = kval[r];
    prev_i = idx[(long)blockIdx.x * k + r];
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    const float inv_t = 1.0f / fmaxf(temperature, 1e-6f);
    const float mx = kval[0];
    float sum = 0.f;
    for (int r = 0; r < k; ++r) {
      float p = __expf((kval[r] - mx) * inv_t);
      probs[(long)blockIdx.x * k + r] = p;
      sum += p;
    }
    for (int r = 0; r < k; ++r) probs[(long)blockIdx.x * k + r] /= sum;
  }
}

void launch_topk_softmax(const float *logits, float *probs, int *idx, int rows,
                         int cols, int k, float temperature, cudaStream_t s) {
  int blk = min(1024, max(32, cdiv(cols, 32) * 32));
  size_t shmem = (32 + 32 + k) * sizeof(float);
  topk_softmax_kernel<<<rows, blk, shmem, s>>>(logits, probs, idx, cols, k,
                                               temperature);
  CUDA_LAST();
}
