// elementwise.cu -- gather, permutation, activation and fp16 cast.
//
// These four are pure bandwidth: ~1 flop per byte moved.  No library can beat
// a coalesced copy, so there is nothing to delegate here -- what matters is
// that they are fused where fusion removes an HBM pass (SwiGLU consumes the
// concatenated gate|up buffer of a *single* GEMM) and vectorised where the
// shape allows 128-bit accesses.
// Reference: Luitjens, "CUDA Pro Tip: Increase Performance with Vectorized
// Memory Access", NVIDIA Developer Blog (2013).
#include "kernels.cuh"

// out[t, :] = table[ids[t], :].  No sqrt(d_model) scaling and no positional
// term: LLaMA-style models normalise at the top of every block and get
// position from RoPE (Touvron et al., arXiv:2302.13971).
__global__ void embedding_kernel(const int *__restrict__ ids,
                                 const float *__restrict__ table,
                                 float *__restrict__ out, int d_model) {
  const int tok = blockIdx.y;
  const float *src = table + (long)ids[tok] * d_model;
  float *dst = out + (long)tok * d_model;
  // Vector path only when every row start is 16-byte aligned, i.e. when the
  // row length is a multiple of 4 (the allocations themselves are 256-byte
  // aligned); otherwise a float4 load would trap on a misaligned address.
  const int d4 = (d_model & 3) ? 0 : d_model;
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

// [B, H, T, D] -> [B, T, H*D]; threadIdx.x runs along D so both sides are
// coalesced (Ruetsch & Micikevicius, "Optimizing Matrix Transpose in CUDA").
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

// out = SiLU(gate) * up, where `in` is the [gate | up] output of one fused
// GEMM (Shazeer, "GLU Variants Improve Transformer", arXiv:2002.05202).
__global__ void swiglu_kernel(const float *__restrict__ in,
                              float *__restrict__ out, int d_ff) {
  const int r = blockIdx.y;
  const float *g = in + (long)r * 2 * d_ff;
  const float *u = g + d_ff;
  float *o = out + (long)r * d_ff;
  for (int c = (blockIdx.x * blockDim.x + threadIdx.x) * 4; c < d_ff;
       c += gridDim.x * blockDim.x * 4) {
    const bool vec = (c + 3 < d_ff) &&
                     ((reinterpret_cast<uintptr_t>(g + c) & 15) == 0) &&
                     ((reinterpret_cast<uintptr_t>(u + c) & 15) == 0) &&
                     ((reinterpret_cast<uintptr_t>(o + c) & 15) == 0);
    if (vec) {
      float4 gv = CFLOAT4(g[c]), uv = CFLOAT4(u[c]), ov;
      ov.x = silu(gv.x) * uv.x; ov.y = silu(gv.y) * uv.y;
      ov.z = silu(gv.z) * uv.z; ov.w = silu(gv.w) * uv.w;
      FLOAT4(o[c]) = ov;
    } else {
      for (int j = c; j < d_ff && j < c + 4; ++j) o[j] = silu(g[j]) * u[j];
    }
  }
}

void launch_swiglu(const float *in, float *out, int rows, int d_ff,
                   cudaStream_t s) {
  const int blk = 256;
  dim3 grd(min(cdiv(cdiv(d_ff, 4), blk), 64), rows);
  swiglu_kernel<<<grd, blk, 0, s>>>(in, out, d_ff);
  CUDA_LAST();
}

// fp32 -> fp16 staging for the tensor-core GEMM path.  __float2half rounds to
// nearest-even in hardware; the pack of two halves lets one thread emit a
// 32-bit store.
__global__ void cast_to_half_kernel(const float *__restrict__ in,
                                    __half *__restrict__ out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  for (; i * 2 + 1 < n; i += stride)
    reinterpret_cast<__half2 *>(out)[i] =
        __floats2half2_rn(in[i * 2], in[i * 2 + 1]);
  if (blockIdx.x * blockDim.x + threadIdx.x == 0 && (n & 1))
    out[n - 1] = __float2half(in[n - 1]);
}

void launch_cast_to_half(const float *in, __half *out, int n, cudaStream_t s) {
  const int blk = 256, half_n = n / 2;
  cast_to_half_kernel<<<max(1, min(4096, cdiv(half_n, blk))), blk, 0, s>>>(in, out, n);
  CUDA_LAST();
}
