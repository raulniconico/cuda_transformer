// attn.cu -- the two kernels that surround the cuBLAS attention GEMMs:
// the fused QKV split + RoPE + cache write, and the causal softmax.
#include "kernels.cuh"
#include <cub/block/block_reduce.cuh>

// ===========================================================================
// qkv_rope_cache_kernel
// ---------------------------------------------------------------------------
// Identical in intent to ../modern/attn_io.cu -- one kernel splits the fused
// QKV GEMM output, applies rotary embeddings to Q and K, and writes K and V
// straight into the KV cache, saving two round trips of the QKV tensor:
//
//     theta_p = pos * base^(-2p/D)
//     [x_p, x_{p+D/2}] <- [ x_p cos - x_{p+D/2} sin ,
//                           x_{p+D/2} cos + x_p sin ]
//
// Rotating q by m and k by n makes <R_m q, R_n k> depend on (m - n) only, so
// position enters attention as a pure relative offset.  Pairing is
// "rotate-half" (p with p + D/2), as in LLaMA and HuggingFace.
//
// The one structural difference from ../modern is `Pos`: the absolute position
// may be read from a device counter instead of a launch argument, because this
// kernel is replayed from a CUDA graph during decoding and a graph's kernel
// arguments are fixed at capture time.  Reading one int from L2 costs nothing
// next to the loads this kernel already does.
//
// References:
//   - Su et al., "RoFormer", arXiv:2104.09864.
//   - Ainslie et al., "GQA", arXiv:2305.13245.
//   - NVIDIA, CUDA C++ Programming Guide, "CUDA Graphs".
// ===========================================================================
__global__ void qkv_rope_cache_kernel(const float *__restrict__ qkv,
                                      float *__restrict__ q_out,
                                      float *__restrict__ k_cache,
                                      float *__restrict__ v_cache, int T, int H,
                                      int Hkv, int D, int T_max, Pos pos0,
                                      float theta) {
  const int p = threadIdx.x;
  if (p >= D / 2) return;
  const int slot = blockIdx.y;
  const int bt = blockIdx.x;
  const int t = bt % T, b = bt / T;
  const int pos = pos0.get() + t;

  const int stride = (H + 2 * Hkv) * D;
  const float *src = qkv + (long)bt * stride + (long)slot * D;

  if (slot >= H + Hkv) {                       // V: straight to the cache
    const int hkv = slot - H - Hkv;
    float *dst = v_cache + (((long)b * Hkv + hkv) * T_max + pos) * D;
    dst[p] = src[p];
    dst[p + D / 2] = src[p + D / 2];
    return;
  }

  const float inv_freq = __powf(theta, -(2.0f * p) / (float)D);
  float sn, cs;
  __sincosf(pos * inv_freq, &sn, &cs);
  const float x0 = src[p], x1 = src[p + D / 2];
  const float y0 = x0 * cs - x1 * sn;
  const float y1 = x1 * cs + x0 * sn;

  float *dst;
  if (slot < H)
    dst = q_out + (((long)b * H + slot) * T + t) * D;
  else {
    const int hkv = slot - H;
    dst = k_cache + (((long)b * Hkv + hkv) * T_max + pos) * D;
  }
  dst[p] = y0;
  dst[p + D / 2] = y1;
}

void launch_qkv_rope_cache(const float *qkv, float *q_out, float *k_cache,
                           float *v_cache, int B, int T, int H, int Hkv, int D,
                           int T_max, Pos pos0, float theta, cudaStream_t s) {
  dim3 grd(B * T, H + 2 * Hkv);
  qkv_rope_cache_kernel<<<grd, D / 2, 0, s>>>(qkv, q_out, k_cache, v_cache, T,
                                              H, Hkv, D, T_max, pos0, theta);
  CUDA_LAST();
}

// ===========================================================================
// causal_softmax_kernel
// ---------------------------------------------------------------------------
// In-place row softmax of the score matrix cuBLAS just wrote, with the
// 1/sqrt(D) scale and the causal mask folded in.
//
// This is the half of attention that cannot be a GEMM, and it is where this
// implementation makes a different trade from ../modern.  FlashAttention keeps
// the scores in registers and never writes them, at the cost of recomputing
// the QK^T tiles inside one big hand-written kernel.  Here the scores *are*
// materialised, so that both matrix products can go to cuBLAS's batched
// tensor-core GEMMs -- which on this GPU run an order of magnitude faster than
// a hand-written kernel can. The price is O(T^2) scratch and two extra passes
// over it; the return is the two GEMMs going ~7x faster.  For inference at
// these context lengths that trade is strongly positive (see the report);
// at T in the tens of thousands the memory term wins and FlashAttention is the
// right kernel again.
//
// Algorithm: one block per query row, single pass, online normaliser
// (Milakov & Gimelshein, arXiv:1805.02867).  Each thread keeps a running
// (max, sum) over its strided slice; the two are combined across the block
// with `cub::BlockReduce` (max, then sum after rescaling each thread's partial
// sum to the block max).  A second pass writes the normalised probabilities,
// with hard zeros in the masked tail -- the tail must be written, not skipped,
// because the following GEMM multiplies the full padded row.
// ===========================================================================
static constexpr int kSoftmaxThreads = 256;

__global__ void causal_softmax_kernel(float *__restrict__ scores, int T,
                                      int ctx, int ctx_stride, Pos pos0,
                                      float scale) {
  using BlockReduce = cub::BlockReduce<float, kSoftmaxThreads>;
  __shared__ typename BlockReduce::TempStorage temp;
  __shared__ float sh_max, sh_sum;

  const int row = blockIdx.x;                  // flat (b, h, i)
  const int i = row % T;
  const int qpos = pos0.get() + i;             // absolute position of the query
  float *s = scores + (long)row * ctx_stride;

  float m = -INFINITY, sum = 0.f;
  for (int j = threadIdx.x; j < ctx; j += kSoftmaxThreads) {
    if (j > qpos) break;                       // causal + padding
    const float v = s[j] * scale;
    if (v > m) { sum = sum * __expf(m - v) + 1.f; m = v; }
    else       { sum += __expf(v - m); }
  }

  const float block_max = BlockReduce(temp).Reduce(m, cub::Max());
  if (threadIdx.x == 0) sh_max = block_max;
  __syncthreads();
  const float M = sh_max;
  sum = (m == -INFINITY) ? 0.f : sum * __expf(m - M);
  __syncthreads();                             // temp storage is reused
  const float block_sum = BlockReduce(temp).Sum(sum);
  if (threadIdx.x == 0) sh_sum = block_sum;
  __syncthreads();
  const float inv = 1.f / sh_sum;

  for (int j = threadIdx.x; j < ctx; j += kSoftmaxThreads)
    s[j] = (j <= qpos) ? __expf(s[j] * scale - M) * inv : 0.f;
}

void launch_causal_softmax(float *scores, int B, int H, int T, int ctx,
                           int ctx_stride, Pos pos0, float scale,
                           cudaStream_t s) {
  causal_softmax_kernel<<<B * H * T, kSoftmaxThreads, 0, s>>>(
      scores, T, ctx, ctx_stride, pos0, scale);
  CUDA_LAST();
}
