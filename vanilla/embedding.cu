// embedding.cu -- token embedding lookup and sinusoidal positional encoding.
#include "kernels.cuh"

// ===========================================================================
// embedding_kernel
// ---------------------------------------------------------------------------
// Algorithm: a gather.  out[t, :] = scale * table[ids[t], :].
//
// One block row per token, threadIdx.x running along the model dimension, so
// each warp copies 32 consecutive floats out of one embedding row: fully
// coalesced on both sides.  There is no arithmetic to speak of, so this kernel
// runs at DRAM bandwidth; the only real design choice is to gather on the GPU
// rather than build the [T, d_model] matrix on the host and copy it, which
// would move d_model times more bytes over PCIe.
//
// `scale` implements the sqrt(d_model) factor of Vaswani et al. 2017 sec. 3.4:
// the embedding table is shared with the pre-softmax output projection, and the
// embeddings are multiplied by sqrt(d_model) so that their variance is
// comparable to the positional encodings that are about to be added to them.
//
// Reference: Vaswani et al. 2017, sec. 3.4 ("Embeddings and Softmax").
// ===========================================================================
__global__ void embedding_kernel(const int *__restrict__ ids,
                                 const float *__restrict__ table,
                                 float *__restrict__ out, int d_model,
                                 float scale) {
  const int tok = blockIdx.y;
  const int id = ids[tok];
  for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < d_model;
       j += gridDim.x * blockDim.x)
    out[(long)tok * d_model + j] = table[(long)id * d_model + j] * scale;
}

void launch_embedding(const int *ids, const float *table, float *out, int ntok,
                      int d_model, float scale, cudaStream_t s) {
  int blk = min(256, max(32, d_model));
  dim3 grd(cdiv(d_model, blk), ntok);
  embedding_kernel<<<grd, blk, 0, s>>>(ids, table, out, d_model, scale);
  CUDA_LAST();
}

// ===========================================================================
// add_sinusoidal_pe_kernel
// ---------------------------------------------------------------------------
// The fixed positional encoding of Vaswani et al. 2017, sec. 3.5:
//
//   PE[pos, 2i]   = sin(pos / 10000^(2i/d_model))
//   PE[pos, 2i+1] = cos(pos / 10000^(2i/d_model))
//
// Each feature pair is a point on the unit circle rotating at its own
// geometric frequency, from one radian per step down to 1/10000 rad per step.
// Because a rotation by a fixed offset k is a *linear* map on each pair,
// PE[pos+k] = R_k PE[pos], the model can learn to attend by relative position;
// and because the encoding is a closed-form function of pos it extrapolates to
// sequence lengths never seen in training.  (The modern/ folder applies the
// same idea multiplicatively to Q and K instead of additively to the
// embeddings -- that is RoPE.)
//
// Algorithm: computed on the fly, one thread per (position, feature) element.
// A table would be d_model*T floats of extra traffic; here each thread does a
// single __powf and a sincos, which is far cheaper than the load it replaces.
// `offset` is the absolute position of the first row, so incremental decoding
// can encode token t without recomputing the prefix.
//
// Reference: Vaswani et al. 2017, sec. 3.5.
// ===========================================================================
__global__ void add_sinusoidal_pe_kernel(float *__restrict__ x, int T,
                                         int d_model, int offset) {
  const int j = blockIdx.x * blockDim.x + threadIdx.x;  // feature index
  if (j >= d_model) return;
  const int t = blockIdx.y;                             // position in sequence
  const int b = blockIdx.z;
  const int pos = t + offset;
  const int pair = j >> 1;                              // i in the formula
  const float inv_freq = __powf(10000.f, -(2.f * pair) / (float)d_model);
  const float angle = pos * inv_freq;
  const float v = (j & 1) ? __cosf(angle) : __sinf(angle);
  x[(((long)b * T + t) * d_model) + j] += v;
}

void launch_add_sinusoidal_pe(float *x, int B, int T, int d_model, int offset,
                              cudaStream_t s) {
  int blk = min(256, max(32, d_model));
  dim3 grd(cdiv(d_model, blk), T, B);
  add_sinusoidal_pe_kernel<<<grd, blk, 0, s>>>(x, T, d_model, offset);
  CUDA_LAST();
}
