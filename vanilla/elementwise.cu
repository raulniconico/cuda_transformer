// elementwise.cu -- residual add and the head reshape/transpose kernels.
#include "kernels.cuh"

// ===========================================================================
// add_residual_kernel
// ---------------------------------------------------------------------------
// Algorithm: grid-stride loop over a flat array, x[i] += res[i].
//
// A grid-stride loop lets one launch configuration cover any problem size: the
// grid is sized to fill the GPU (not to the data), and each thread strides by
// gridDim.x*blockDim.x until the array is consumed.  That keeps occupancy and
// the number of resident blocks independent of n, and makes the kernel
// trivially correct for n that is not a multiple of the block size.
//
// This is the "Add" half of the "Add & Norm" sublayer of Vaswani et al. (2017)
// section 3.1: every sublayer computes LayerNorm(x + Sublayer(x)).
//
// Reference: Harris, "CUDA Pro Tip: Write Flexible Kernels with Grid-Stride
// Loops", NVIDIA Developer Blog (2013).
// ===========================================================================
__global__ void add_residual_kernel(float *__restrict__ x,
                                    const float *__restrict__ res, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += gridDim.x * blockDim.x)
    x[i] += res[i];
}

void launch_add_residual(float *x, const float *res, int n, cudaStream_t s) {
  int blk = 256, grd = min(cdiv(n, blk), 4096);
  add_residual_kernel<<<grd, blk, 0, s>>>(x, res, n);
  CUDA_LAST();
}

// ===========================================================================
// split_heads_kernel / merge_heads_kernel
// ---------------------------------------------------------------------------
// Algorithm: a pure index permutation (a 4-D transpose), no arithmetic.
//
//   split:  [B, T, H*D]  ->  [B, H, T, D]
//   merge:  [B, H, T, D]  ->  [B, T, H*D]
//
// Multi-head attention (Vaswani et al. 2017, sec. 3.2.2) projects once into
// H*D features and then treats the result as H independent D-dimensional
// attention problems.  The batched GEMM in attention wants each (batch, head)
// pair to be a contiguous [T, D] matrix, so the head axis has to be hoisted in
// front of the time axis -- that is exactly what these two kernels do.
//
// Implementation: one thread per element, indexed so that threadIdx.x runs
// along D (the fastest axis of *both* layouts).  Consecutive threads therefore
// read consecutive addresses and write consecutive addresses, so both sides of
// the copy are fully coalesced and no shared-memory staging is needed -- unlike
// a 2-D matrix transpose, where one side is necessarily strided and a shared
// tile is required.
//
// References: Vaswani et al., "Attention Is All You Need", NeurIPS 2017,
// sec. 3.2.2; Ruetsch & Micikevicius, "Optimizing Matrix Transpose in CUDA",
// NVIDIA (2009) -- for why the D-major indexing is the point.
// ===========================================================================
__global__ void split_heads_kernel(const float *__restrict__ in,
                                   float *__restrict__ out, int B, int T, int H,
                                   int D) {
  int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= D) return;
  int t = blockIdx.y;
  int h = blockIdx.z % H, b = blockIdx.z / H;
  out[(((long)b * H + h) * T + t) * D + d] = in[((long)b * T + t) * H * D + h * D + d];
}

__global__ void merge_heads_kernel(const float *__restrict__ in,
                                   float *__restrict__ out, int B, int T, int H,
                                   int D) {
  int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= D) return;
  int t = blockIdx.y;
  int h = blockIdx.z % H, b = blockIdx.z / H;
  out[((long)b * T + t) * H * D + h * D + d] = in[(((long)b * H + h) * T + t) * D + d];
}

void launch_split_heads(const float *in, float *out, int B, int T, int H, int D,
                        cudaStream_t s) {
  int blk = min(D, 256);
  dim3 grd(cdiv(D, blk), T, B * H);
  split_heads_kernel<<<grd, blk, 0, s>>>(in, out, B, T, H, D);
  CUDA_LAST();
}
void launch_merge_heads(const float *in, float *out, int B, int T, int H, int D,
                        cudaStream_t s) {
  int blk = min(D, 256);
  dim3 grd(cdiv(D, blk), T, B * H);
  merge_heads_kernel<<<grd, blk, 0, s>>>(in, out, B, T, H, D);
  CUDA_LAST();
}
