// flash_attn.cu -- FlashAttention-style fused attention: prefill and decode.
#include "kernels.cuh"

// ===========================================================================
//                      The online-softmax recurrence
// ---------------------------------------------------------------------------
// Standard attention computes S = QK^T/sqrt(D), materialises it, softmaxes it,
// then multiplies by V.  Its cost is O(T^2) *memory*, and at realistic T the
// operation is bound by writing and re-reading S from HBM, not by the two
// matrix products.
//
// FlashAttention removes S entirely by streaming over the keys and keeping a
// *running* softmax.  For a query row, after processing tiles 1..i the kernel
// holds only three things:
//
//     m_i = max over the scores seen so far
//     l_i = sum of exp(score - m_i) over the scores seen so far
//     o_i = sum of exp(score - m_i) * v      (an unnormalised D-vector)
//
// On a new tile with local max m' and local weights p_j = exp(s_j - m_new),
// where m_new = max(m_i, m'):
//
//     alpha = exp(m_i - m_new)                     (correction factor)
//     l_{i+1} = alpha * l_i + sum_j p_j
//     o_{i+1} = alpha * o_i + sum_j p_j v_j
//
// and the answer is o_T / l_T.  Every partial state is exactly the softmax of
// the prefix seen so far, so a single pass over K and V suffices: the
// algebraic identity that makes this exact is the shift-invariance of softmax,
// applied incrementally (Milakov & Gimelshein's *online* normaliser).
//
// Consequences: attention memory becomes O(T) instead of O(T^2); HBM traffic
// drops from O(T^2) to O(T*D) per head; and the whole of QK^T, the softmax and
// PV fuse into one kernel, so the intermediate never leaves shared memory and
// registers.  Numerically it is *more* stable than the 3-pass version, not
// less: every exponent is taken relative to a running maximum.
//
// References:
//   - Dao, Fu, Ermon, Rudra, Re, "FlashAttention: Fast and Memory-Efficient
//     Exact Attention with IO-Awareness", NeurIPS 2022, arXiv:2205.14135.
//   - Dao, "FlashAttention-2", arXiv:2307.08691 (the Q-outer / KV-inner loop
//     order and per-warp query ownership used below).
//   - Milakov & Gimelshein, "Online normalizer calculation for softmax",
//     arXiv:1805.02867.
//   - Rabe & Staats, "Self-attention Does Not Need O(n^2) Memory",
//     arXiv:2112.05682.
// ===========================================================================

#define MAX_D 128            // supported head dimension (must be a multiple of 32)
#define ACC_PER_LANE (MAX_D / 32)

// ===========================================================================
// flash_prefill_kernel
// ---------------------------------------------------------------------------
// Parallel decomposition (FlashAttention-2 order: queries outer, keys inner):
//   grid  = (ceil(T / WARPS), B*H)     -- one block per tile of WARPS queries
//   block = WARPS * 32 threads         -- **one warp owns one query row**
//
// Per KV tile of Bc = 32 keys:
//   * the whole block cooperatively stages K and V tiles into shared memory
//     (coalesced, reused by all WARPS queries in the block -- this is the tile
//     reuse that makes the kernel compute-bound);
//   * inside a warp, **lane j scores key j**: it reads the query row from
//     shared memory and the key row from the shared tile, so the 32 scores of
//     a tile are computed in parallel with no cross-lane traffic;
//   * the tile max and tile sum are warp-shuffle reductions (5 steps each),
//     which is why one warp per query is the natural mapping;
//   * the probabilities are published to shared memory, and the output
//     accumulation flips the parallelism around: **lane i owns head dimensions
//     i, i+32, ...** and walks the 32 keys, so the reads of Vs[j][d] are
//     stride-1 across lanes and bank-conflict-free, and each lane's
//     accumulator (ACC_PER_LANE floats) lives in registers for the whole
//     kernel.
//
// The online rescale (`alpha`) is applied to l and to every accumulator
// register at each tile boundary.
//
// Causal masking is two-level: whole KV tiles beyond the block's last query
// are never loaded (the loop bound), and inside the last tile individual keys
// are masked to -inf.  With `pos0 > 0` (a prefill that extends an existing
// cache) query t sits at absolute position pos0 + t, so the causal test is on
// absolute positions.
//
// Grouped-query attention: the KV head is h / (H / Hkv), so several query
// heads read the same cache rows -- they hit in L2 and cost no extra DRAM.
// ===========================================================================
template <int WARPS, int BC>
__global__ void flash_prefill_kernel(const float *__restrict__ q,
                                     const float *__restrict__ k_cache,
                                     const float *__restrict__ v_cache,
                                     float *__restrict__ out, int H, int Hkv,
                                     int T, int T_max, int D, int pos0) {
  extern __shared__ float sm[];
  // K rows are padded by one float.  In the scoring loop lane j reads
  // Ks[j*stride + d]: with stride == D (a multiple of 32 for every real head
  // dimension) every lane lands in the same shared-memory bank, a 32-way
  // conflict that serialises the hottest loop in the kernel.  stride = D + 1
  // shifts each row by one bank and makes the read conflict-free.  V is not
  // padded: its loop has lanes running along d, which is already stride-1.
  const int ks = D + 1;
  float *Ks = sm;                       // [BC][D+1]
  float *Vs = Ks + BC * ks;             // [BC][D]
  float *Qs = Vs + BC * D;              // [WARPS][D]
  float *Ps = Qs + WARPS * D;           // [WARPS][BC]
  float *red = Ps + WARPS * BC;         // [WARPS] scratch (unused padding)

  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int bh = blockIdx.y;
  const int b = bh / H, h = bh % H;
  const int hkv = h / (H / Hkv);                       // GQA mapping
  const int q_row = blockIdx.x * WARPS + warp;         // query index in [0, T)
  const int q_pos = pos0 + q_row;                      // absolute position
  const int ctx = pos0 + T;                            // total keys available
  const float scale = rsqrtf((float)D);

  // stage this warp's query row (registers would need D/32 per lane; shared is
  // simpler and is read by all 32 lanes as a broadcast).
  const float *qp = q + (((long)b * H + h) * T + min(q_row, T - 1)) * D;
  for (int d = lane; d < D; d += 32) Qs[warp * D + d] = qp[d];

  float m = -INFINITY, l = 0.f;
  float acc[ACC_PER_LANE];
#pragma unroll
  for (int i = 0; i < ACC_PER_LANE; ++i) acc[i] = 0.f;

  // last key any query in this block may see (causal) -> tile loop bound
  const int last_q_pos = pos0 + min(blockIdx.x * WARPS + WARPS - 1, T - 1);
  const int kv_end = min(ctx, last_q_pos + 1);

  const float *kb = k_cache + ((long)b * Hkv + hkv) * T_max * D;
  const float *vb = v_cache + ((long)b * Hkv + hkv) * T_max * D;

  for (int kv0 = 0; kv0 < kv_end; kv0 += BC) {
    __syncthreads();
    for (int idx = tid; idx < BC * D; idx += blockDim.x) {
      const int r = idx / D, c = idx - r * D;
      const int pos = kv0 + r;
      Ks[r * ks + c] = (pos < kv_end) ? kb[(long)pos * D + c] : 0.f;
      Vs[idx] = (pos < kv_end) ? vb[(long)pos * D + c] : 0.f;
    }
    __syncthreads();
    if (q_row >= T) continue;   // inactive warp still had to hit the barriers

    // ---- score: lane j handles key j of the tile ----
    const int kpos = kv0 + lane;
    float s = -INFINITY;
    if (kpos < kv_end && kpos <= q_pos) {
      const float *kr = Ks + (long)lane * ks;
      const float *qr = Qs + warp * D;
      float dot = 0.f;
      for (int d = 0; d < D; ++d) dot = fmaf(qr[d], kr[d], dot);
      s = dot * scale;
    }

    // ---- online softmax update ----
    const float m_tile = warp_reduce_max(s);
    const float m_new = fmaxf(m, m_tile);
    const float alpha = (m == -INFINITY) ? 0.f : __expf(m - m_new);
    const float p = (s == -INFINITY) ? 0.f : __expf(s - m_new);
    const float l_tile = warp_reduce_sum(p);
    l = l * alpha + l_tile;
    m = m_new;
    Ps[warp * BC + lane] = p;
    __syncwarp();

    // ---- accumulate: lane i owns dims i, i+32, ... ----
#pragma unroll
    for (int i = 0; i < ACC_PER_LANE; ++i) {
      const int d = lane + i * 32;
      if (d >= D) break;
      float a = acc[i] * alpha;
      for (int j = 0; j < BC; ++j) a = fmaf(Ps[warp * BC + j], Vs[(long)j * D + d], a);
      acc[i] = a;
    }
  }

  if (q_row >= T) return;
  const float inv = (l > 0.f) ? 1.f / l : 0.f;
  float *op = out + (((long)b * H + h) * T + q_row) * D;
#pragma unroll
  for (int i = 0; i < ACC_PER_LANE; ++i) {
    const int d = lane + i * 32;
    if (d < D) op[d] = acc[i] * inv;
  }
  (void)red;
}

void launch_flash_prefill(const float *q, const float *k_cache,
                          const float *v_cache, float *out, int B, int H,
                          int Hkv, int T, int T_max, int D, int pos0,
                          cudaStream_t s) {
  constexpr int WARPS = 4, BC = 32;
  dim3 grd(cdiv(T, WARPS), B * H);
  size_t shmem = (BC * (D + 1) + BC * D + WARPS * D + WARPS * BC + WARPS) * sizeof(float);
  flash_prefill_kernel<WARPS, BC><<<grd, WARPS * 32, shmem, s>>>(
      q, k_cache, v_cache, out, H, Hkv, T, T_max, D, pos0);
  CUDA_LAST();
}

// ===========================================================================
// flash_decode_kernel
// ---------------------------------------------------------------------------
// Decoding attends *one* query against the whole cache.  The prefill kernel
// would leave 31/32 of every warp idle here (one query, one warp), and the
// operation is a pure streaming read of the KV cache -- roughly
// 2 * Hkv * ctx * D * 4 bytes per layer per step, with only 4 flops per byte.
// So the decode kernel is designed around one goal: read the cache once, from
// as many warps as possible, at full coalescing.
//
// Algorithm ("Flash-Decoding": split the *keys* across workers):
//   * grid = (B*H), block = WARPS*32;
//   * warp w takes keys w, w + WARPS, w + 2*WARPS, ... and runs the same
//     online-softmax recurrence over its own subsequence, holding a private
//     (m, l, acc) state -- partial attention over a subset of keys;
//   * within a warp the parallelism is over the head dimension: lane i owns
//     dims i, i+32, ..., so both the K row and the V row are read with
//     consecutive lanes touching consecutive addresses (fully coalesced), and
//     the score is one warp-shuffle sum;
//   * finally the WARPS partial results are merged with the *same* rescaling
//     identity that combines two tiles inside a warp:
//         M = max_w m_w,   l = sum_w exp(m_w - M) l_w,
//         o = sum_w exp(m_w - M) o_w  /  l
//     which is exact, not an approximation.
//
// This is the split-K trick applied to attention, and it is what keeps decode
// from being latency-bound at long context: without it a single warp would
// walk thousands of keys serially.
//
// Reference: Dao et al., "Flash-Decoding for long-context inference",
// (2023) https://crfm.stanford.edu/2023/10/12/flashdecoding.html; the merge
// formula is the FlashAttention rescaling identity.
// ===========================================================================
template <int WARPS>
__global__ void flash_decode_kernel(const float *__restrict__ q,
                                    const float *__restrict__ k_cache,
                                    const float *__restrict__ v_cache,
                                    float *__restrict__ out, int H, int Hkv,
                                    int ctx, int T_max, int D) {
  extern __shared__ float sm[];
  float *sq = sm;                  // [D]        the query row
  float *sm_m = sq + D;            // [WARPS]
  float *sm_l = sm_m + WARPS;      // [WARPS]
  float *sacc = sm_l + WARPS;      // [WARPS][D]

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int bh = blockIdx.x, b = bh / H, h = bh % H;
  const int hkv = h / (H / Hkv);
  const float scale = rsqrtf((float)D);

  const float *qp = q + (long)bh * D;
  for (int d = tid; d < D; d += blockDim.x) sq[d] = qp[d];
  __syncthreads();

  float qreg[ACC_PER_LANE], acc[ACC_PER_LANE];
#pragma unroll
  for (int i = 0; i < ACC_PER_LANE; ++i) {
    const int d = lane + i * 32;
    qreg[i] = (d < D) ? sq[d] : 0.f;
    acc[i] = 0.f;
  }

  const float *kb = k_cache + ((long)b * Hkv + hkv) * T_max * D;
  const float *vb = v_cache + ((long)b * Hkv + hkv) * T_max * D;

  float m = -INFINITY, l = 0.f;
  for (int j = warp; j < ctx; j += WARPS) {
    const float *kr = kb + (long)j * D;
    float dot = 0.f;
#pragma unroll
    for (int i = 0; i < ACC_PER_LANE; ++i) {
      const int d = lane + i * 32;
      if (d < D) dot = fmaf(qreg[i], kr[d], dot);
    }
    const float s = warp_reduce_sum(dot) * scale;

    const float m_new = fmaxf(m, s);
    const float alpha = (m == -INFINITY) ? 0.f : __expf(m - m_new);
    const float p = __expf(s - m_new);
    l = l * alpha + p;
    m = m_new;
    const float *vr = vb + (long)j * D;
#pragma unroll
    for (int i = 0; i < ACC_PER_LANE; ++i) {
      const int d = lane + i * 32;
      if (d < D) acc[i] = fmaf(p, vr[d], acc[i] * alpha);
    }
  }

  // ---- publish the per-warp partial states ----
  if (lane == 0) { sm_m[warp] = m; sm_l[warp] = l; }
#pragma unroll
  for (int i = 0; i < ACC_PER_LANE; ++i) {
    const int d = lane + i * 32;
    if (d < D) sacc[warp * D + d] = acc[i];
  }
  __syncthreads();

  // ---- merge WARPS partials with the flash rescaling identity ----
  if (warp == 0) {
    float M = -INFINITY;
    for (int w = 0; w < WARPS; ++w) M = fmaxf(M, sm_m[w]);
    float L = 0.f;
    for (int w = 0; w < WARPS; ++w)
      L += (sm_m[w] == -INFINITY) ? 0.f : __expf(sm_m[w] - M) * sm_l[w];
    const float inv = (L > 0.f) ? 1.f / L : 0.f;
    for (int d = lane; d < D; d += 32) {
      float o = 0.f;
      for (int w = 0; w < WARPS; ++w)
        o += (sm_m[w] == -INFINITY) ? 0.f
                                    : __expf(sm_m[w] - M) * sacc[w * D + d];
      out[(long)bh * D + d] = o * inv;
    }
  }
}

void launch_flash_decode(const float *q, const float *k_cache,
                         const float *v_cache, float *out, int B, int H,
                         int Hkv, int ctx, int T_max, int D, cudaStream_t s) {
  constexpr int WARPS = 8;
  size_t shmem = (D + 2 * WARPS + WARPS * D) * sizeof(float);
  flash_decode_kernel<WARPS><<<B * H, WARPS * 32, shmem, s>>>(
      q, k_cache, v_cache, out, H, Hkv, ctx, T_max, D);
  CUDA_LAST();
}
