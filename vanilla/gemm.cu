// gemm.cu -- dense matrix multiplication kernels.
#include "kernels.cuh"

// ===========================================================================
// gemm_naive_kernel
// ---------------------------------------------------------------------------
// Algorithm: the textbook definition of matrix product.  One CUDA thread owns
// one output element C[m][n] and walks the whole K dimension in a serial loop,
// reading A[m][k] and B[k][n] straight from global memory.
//
// Cost model: 2*M*N*K flops against 2*M*N*K global loads, i.e. an arithmetic
// intensity of 1 flop per load.  The kernel is therefore completely
// memory-bound; it exists only as the correctness/performance baseline that
// the tiled kernel below is measured against.  (The A read is broadcast across
// the warp and the B read is coalesced, so it is not as catastrophic as it
// could be, but no value is ever reused.)
//
// Reference: NVIDIA CUDA C++ Programming Guide, "Shared Memory / Matrix
// Multiplication" (the same example, before tiling is introduced).
// ===========================================================================
__global__ void gemm_naive_kernel(const float *__restrict__ A,
                                  const float *__restrict__ B,
                                  const float *__restrict__ bias,
                                  float *__restrict__ C, int M, int N, int K) {
  int n = blockIdx.x * blockDim.x + threadIdx.x;
  int m = blockIdx.y * blockDim.y + threadIdx.y;
  if (m >= M || n >= N) return;
  float acc = 0.f;
  for (int k = 0; k < K; ++k) acc += A[(long)m * K + k] * B[(long)k * N + n];
  if (bias) acc += bias[n];
  C[(long)m * N + n] = acc;
}

void launch_gemm_naive(const float *A, const float *B, const float *bias,
                       float *C, int M, int N, int K, cudaStream_t s) {
  dim3 blk(16, 16);
  dim3 grd(cdiv(N, 16), cdiv(M, 16));
  gemm_naive_kernel<<<grd, blk, 0, s>>>(A, B, bias, C, M, N, K);
  CUDA_LAST();
}

// ===========================================================================
// gemm_tiled_kernel<TS>
// ---------------------------------------------------------------------------
// Algorithm: classical shared-memory *blocked* (tiled) GEMM.
//
//   1. The output C is cut into TS x TS tiles; one thread block owns one tile
//      and one thread owns one element of it.
//   2. The K dimension is walked in chunks of TS.  For each chunk the block
//      cooperatively stages a TS x TS tile of A and a TS x TS tile of B into
//      shared memory (each thread loads exactly one element of each), calls
//      __syncthreads(), then every thread accumulates the TS partial products
//      that its output element needs out of shared memory, and syncs again
//      before the tiles are overwritten.
//
// Why it is faster: each element staged in shared memory is read TS times by
// TS different threads, so global traffic drops from 2*M*N*K to
// 2*M*N*K/TS words -- arithmetic intensity rises from 1 to TS flops/load.
// With TS = 32 that is a 32x reduction in DRAM traffic, which moves the kernel
// from bandwidth-bound to (nearly) compute-bound at these sizes.
//
// Two implementation details worth naming:
//   * Shared tiles are padded to [TS][TS+1].  Shared memory has 32 banks of 4
//     bytes; an unpadded [32][32] float tile makes a whole column live in one
//     bank, so the column-wise read of Bs would serialise into a 32-way bank
//     conflict.  The +1 skew shifts each row by one bank and removes it.
//   * Bounds are handled by zero-padding the staged tiles rather than by
//     branching in the inner loop, so the inner loop stays fully unrollable
//     and divergence-free for ragged M/N/K.
//
// Extras folded in so the Transformer never needs a separate pass:
//   * `trans_b` reads B as [N, K] (PyTorch nn.Linear weight layout) instead of
//     [K, N]; this is the "B^T" GEMM used by every projection, and it is also
//     how Q @ K^T is computed inside attention.
//   * `alpha` scales the product (attention's 1/sqrt(d_k)) and `bias` adds a
//     broadcast row vector, both fused into the epilogue for free.
//   * blockIdx.z selects a batch element; a stride of 0 broadcasts one matrix
//     over the whole batch (used to share a weight across all sequences).
//
// Measured reality (RTX 5060 Laptop, sm_120, fp32, N=2048): naive reaches
// ~1.17 TFLOP/s and this kernel ~0.96 TFLOP/s -- the textbook kernel *loses*.
// The reason is worth stating plainly, because it is the whole motivation for
// ../modern/gemm.cu: with one output element per thread the inner loop issues
// two shared-memory loads per FMA, so the kernel is now limited by shared
// memory bandwidth rather than by DRAM, while the naive kernel's reuse is
// served for free by a large L1/L2 hierarchy that did not exist when this
// optimisation was written.  The fix is *register* blocking -- give each
// thread a TMxTN micro-tile so each staged value is reused from registers --
// which is what the modern folder implements and where the real speedup lives.
//
// References:
//   - Volkov & Demmel, "Benchmarking GPUs to Tune Dense Linear Algebra",
//     SC'08 (blocking + register reuse on GPUs).
//   - NVIDIA CUDA C++ Programming Guide, ch. "Shared Memory".
//   - Kirk & Hwu, "Programming Massively Parallel Processors", ch. 4-5.
// ===========================================================================
template <int TS>
__global__ void gemm_tiled_kernel(const float *__restrict__ A,
                                  const float *__restrict__ B,
                                  const float *__restrict__ bias,
                                  float *__restrict__ C, int M, int N, int K,
                                  long strideA, long strideB, long strideC,
                                  bool trans_b, float alpha) {
  __shared__ float As[TS][TS + 1];
  __shared__ float Bs[TS][TS + 1];

  const int tx = threadIdx.x, ty = threadIdx.y;
  const int col = blockIdx.x * TS + tx;   // n index of this thread's output
  const int row = blockIdx.y * TS + ty;   // m index of this thread's output
  A += (long)blockIdx.z * strideA;
  B += (long)blockIdx.z * strideB;
  C += (long)blockIdx.z * strideC;

  float acc = 0.f;
  const int ntiles = (K + TS - 1) / TS;
  for (int t = 0; t < ntiles; ++t) {
    const int ka = t * TS + tx;  // k index read by this thread for A
    const int kb = t * TS + ty;  // k index read by this thread for B
    As[ty][tx] = (row < M && ka < K) ? A[(long)row * K + ka] : 0.f;
    if (trans_b)  // B is [N, K]
      Bs[ty][tx] = (col < N && kb < K) ? B[(long)col * K + kb] : 0.f;
    else          // B is [K, N]
      Bs[ty][tx] = (col < N && kb < K) ? B[(long)kb * N + col] : 0.f;
    __syncthreads();
#pragma unroll
    for (int k = 0; k < TS; ++k) acc = fmaf(As[ty][k], Bs[k][tx], acc);
    __syncthreads();
  }
  if (row < M && col < N) {
    acc *= alpha;
    if (bias) acc += bias[col];
    C[(long)row * N + col] = acc;
  }
}

void launch_gemm(const float *A, const float *B, const float *bias, float *C,
                 int batch, int M, int N, int K, long strideA, long strideB,
                 long strideC, bool trans_b, float alpha, cudaStream_t s) {
  constexpr int TS = 32;
  dim3 blk(TS, TS);
  dim3 grd(cdiv(N, TS), cdiv(M, TS), batch);
  gemm_tiled_kernel<TS><<<grd, blk, 0, s>>>(A, B, bias, C, M, N, K, strideA,
                                            strideB, strideC, trans_b, alpha);
  CUDA_LAST();
}
