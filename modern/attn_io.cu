// attn_io.cu -- fused QKV split + rotary embedding + KV-cache write.
#include "kernels.cuh"

// ===========================================================================
// qkv_rope_cache_kernel
// ---------------------------------------------------------------------------
// One kernel that does everything between the QKV projection and attention:
//
//   1. **Split the fused QKV buffer.**  The three projections are computed as a
//      single GEMM into [B, T, (H + 2*Hkv) * D] -- one weight matrix, one
//      launch, and the activation x is read from HBM once instead of three
//      times.  This kernel slices that buffer into Q, K and V.
//
//   2. **Apply RoPE to Q and K** (not V).
//
//   3. **Write K and V straight into the KV cache** at their absolute
//      positions, so no separate "append to cache" pass ever touches them.
//
// Fusing the three saves two full round trips of the QKV tensor through HBM.
//
// --- Rotary Position Embedding (Su et al., "RoFormer", arXiv:2104.09864) ----
// Absolute sinusoidal PE (see ../vanilla/embedding.cu) *adds* position to the
// embedding.  RoPE instead *rotates* each 2-D feature pair of q and k by an
// angle proportional to the token's absolute position:
//
//     theta_p = pos * base^(-2p/D)
//     [x_p, x_{p+D/2}] <- [ x_p cos - x_{p+D/2} sin ,
//                           x_{p+D/2} cos + x_p sin ]
//
// The point is what happens inside the dot product: rotating q by m and k by n
// makes <R_m q, R_n k> depend on m and n only through (m - n).  Position
// enters attention as a pure *relative* offset, with no learned position table
// and no additive term, and the same weights extrapolate to longer contexts
// (and can be stretched -- NTK/YaRN scaling -- by changing `base` alone).
//
// Pairing convention: this uses the "rotate-half" pairing (p with p + D/2)
// used by LLaMA and the HuggingFace implementations, not the adjacent-pair
// (2i, 2i+1) pairing of the original paper.  The two are related by a fixed
// permutation of the head dimension and are mathematically equivalent as long
// as q and k use the same one.
//
// Algorithm: one block per (token, head-slot), one thread per rotation pair,
// so a thread reads exactly the two elements it rotates and writes them to
// their destination (q buffer, or the cache row for this position).  All reads
// and writes are contiguous within the half-rows, so the kernel is coalesced
// and bandwidth-bound.  cos/sin are computed on the fly with __sincosf --
// cheaper than the table load it would replace.
//
// Grouped-query attention (Ainslie et al., "GQA", arXiv:2305.13245) shows up
// here as nothing more than the head-slot layout: H query heads but only Hkv
// key/value heads, so the cache is Hkv/H the size.  The mapping from query
// head to KV head lives in the attention kernel.
//
// References:
//   - Su et al., "RoFormer: Enhanced Transformer with Rotary Position
//     Embedding", arXiv:2104.09864.
//   - Ainslie et al., "GQA: Training Generalized Multi-Query Transformer
//     Models from Multi-Head Checkpoints", EMNLP 2023, arXiv:2305.13245.
//   - Shazeer, "Fast Transformer Decoding: One Write-Head is All You Need",
//     arXiv:1911.02150 (MQA, the Hkv = 1 limit).
// ===========================================================================
__global__ void qkv_rope_cache_kernel(const float *__restrict__ qkv,
                                      float *__restrict__ q_out,
                                      float *__restrict__ k_cache,
                                      float *__restrict__ v_cache, int T, int H,
                                      int Hkv, int D, int T_max, int pos0,
                                      float theta) {
  const int p = threadIdx.x;                 // rotation pair index, < D/2
  if (p >= D / 2) return;
  const int slot = blockIdx.y;               // 0..H+2*Hkv-1
  const int bt = blockIdx.x;                 // flat (batch, time)
  const int t = bt % T, b = bt / T;
  const int pos = pos0 + t;

  const int stride = (H + 2 * Hkv) * D;
  const float *src = qkv + (long)bt * stride + (long)slot * D;

  if (slot >= H + Hkv) {                     // ---- V: copy to cache, no RoPE
    const int hkv = slot - H - Hkv;
    float *dst = v_cache + (((long)b * Hkv + hkv) * T_max + pos) * D;
    dst[p] = src[p];
    dst[p + D / 2] = src[p + D / 2];
    return;
  }

  // ---- Q or K: rotate the pair (p, p + D/2) by pos * theta^(-2p/D)
  const float inv_freq = __powf(theta, -(2.0f * p) / (float)D);
  float sn, cs;
  __sincosf(pos * inv_freq, &sn, &cs);
  const float x0 = src[p], x1 = src[p + D / 2];
  const float y0 = x0 * cs - x1 * sn;
  const float y1 = x1 * cs + x0 * sn;

  float *dst;
  if (slot < H)                              // query head -> [B, H, T, D]
    dst = q_out + (((long)b * H + slot) * T + t) * D;
  else {                                     // key head -> cache at `pos`
    const int hkv = slot - H;
    dst = k_cache + (((long)b * Hkv + hkv) * T_max + pos) * D;
  }
  dst[p] = y0;
  dst[p + D / 2] = y1;
}

void launch_qkv_rope_cache(const float *qkv, float *q_out, float *k_cache,
                           float *v_cache, int B, int T, int H, int Hkv, int D,
                           int T_max, int pos0, float theta, cudaStream_t s) {
  dim3 grd(B * T, H + 2 * Hkv);
  qkv_rope_cache_kernel<<<grd, D / 2, 0, s>>>(qkv, q_out, k_cache, v_cache, T,
                                              H, Hkv, D, T_max, pos0, theta);
  CUDA_LAST();
}
