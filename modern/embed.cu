// embed.cu -- token embedding lookup and the head-merge permutation.
#include "kernels.cuh"

// ===========================================================================
// embedding_kernel
// ---------------------------------------------------------------------------
// out[t, :] = table[ids[t], :]  -- a coalesced gather, one block row per token
// with threads running along the model dimension via float4 loads.
//
// Unlike the 2017 model (../vanilla/embedding.cu) there is **no sqrt(d_model)
// scaling**: LLaMA-style models normalise the stream with RMSNorm at the top
// of every block, so the input scale is absorbed by the first norm's learned
// gain and the extra factor is redundant.  There is also nothing positional
// added here at all -- position enters only through RoPE inside attention.
//
// Reference: Touvron et al., "LLaMA: Open and Efficient Foundation Language
// Models", arXiv:2302.13971.
// ===========================================================================
__global__ void embedding_kernel(const int *__restrict__ ids,
                                 const float *__restrict__ table,
                                 float *__restrict__ out, int d_model) {
  const int tok = blockIdx.y;
  const float *src = table + (long)ids[tok] * d_model;
  float *dst = out + (long)tok * d_model;
  const int d4 = d_model & ~3;
  for (int j = (blockIdx.x * blockDim.x + threadIdx.x) * 4; j < d4;
       j += gridDim.x * blockDim.x * 4)
    FLOAT4(dst[j]) = CFLOAT4(src[j]);
  for (int j = d4 + blockIdx.x * blockDim.x + threadIdx.x; j < d_model;
       j += gridDim.x * blockDim.x)
    dst[j] = src[j];
}

void launch_embedding(const int *ids, const float *table, float *out, int ntok,
                      int d_model, cudaStream_t s) {
  int blk = min(256, max(32, cdiv(d_model, 4)));
  dim3 grd(cdiv(cdiv(d_model, 4), blk), ntok);
  embedding_kernel<<<grd, blk, 0, s>>>(ids, table, out, d_model);
  CUDA_LAST();
}

// ===========================================================================
// merge_heads_kernel
// ---------------------------------------------------------------------------
// [B, H, T, D] -> [B, T, H*D]: the inverse of the head split, needed because
// attention produces head-major output while the output projection consumes a
// [tokens, d_model] matrix.
//
// There is no matching *split* kernel in this implementation: the split is
// fused into `qkv_rope_cache_kernel` (see attn_io.cu), which writes Q directly
// in head-major layout and K/V directly into the cache.  This one permutation
// is all that remains of what was two kernels plus a materialised transpose in
// the vanilla version.
//
// threadIdx.x runs along D, the fastest axis of both layouts, so reads and
// writes are both coalesced and no shared-memory staging is required.
// Reference: Ruetsch & Micikevicius, "Optimizing Matrix Transpose in CUDA",
// NVIDIA (2009), for why the D-major mapping is what avoids the strided side.
// ===========================================================================
__global__ void merge_heads_kernel(const float *__restrict__ in,
                                   float *__restrict__ out, int T, int H,
                                   int D) {
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= D) return;
  const int t = blockIdx.y;
  const int h = blockIdx.z % H, b = blockIdx.z / H;
  out[((long)b * T + t) * H * D + h * D + d] =
      in[(((long)b * H + h) * T + t) * D + d];
}

void launch_merge_heads(const float *in, float *out, int B, int T, int H, int D,
                        cudaStream_t s) {
  int blk = min(D, 256);
  dim3 grd(cdiv(D, blk), T, B * H);
  merge_heads_kernel<<<grd, blk, 0, s>>>(in, out, T, H, D);
  CUDA_LAST();
}
