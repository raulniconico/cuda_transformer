// gemm.cu -- register-blocked SGEMM, skinny GEMV, and a tensor-core HGEMM.
#include "kernels.cuh"
#include <mma.h>

// ===========================================================================
// sgemm_rt_kernel<TRANS_B>  -- register-blocked (a.k.a. "thread-tiled") SGEMM
// ---------------------------------------------------------------------------
// This is the kernel that fixes the negative result measured in
// ../vanilla/gemm.cu: a purely shared-memory-tiled GEMM issues two shared
// loads per FMA and is therefore limited by shared-memory bandwidth, not DRAM.
//
// The fix is a *second* level of blocking, in registers:
//
//   global memory  --(BM x BK, BK x BN tiles)-->  shared memory
//   shared memory  --(TM, TN slivers)---------->  registers
//   registers      --(TM x TN outer product)---->  accumulators
//
// Configuration used here: BM=BN=128, BK=8, TM=TN=8, 256 threads/block.
//   * one block computes a 128x128 output tile;
//   * one thread owns an 8x8 micro-tile of it, held in 64 accumulator
//     registers;
//   * per k-step a thread loads 8 values of A and 8 of B from shared memory
//     and performs 64 FMAs -- 16 shared loads per 64 FMAs, i.e. 0.25 loads per
//     FMA instead of 2.  That is an 8x reduction in shared-memory traffic and
//     is what moves the kernel from LDS-bound to FMA-bound.
//
// Three further details, each worth its own line:
//
//  1. **float4 global loads.** Each thread moves its share of both tiles with
//     128-bit LDG.E.128 instructions (`float4`), quartering the number of
//     memory instructions.  The tile geometry is chosen so that 256 threads x
//     4 floats = 1024 = BM*BK = BN*BK exactly, i.e. every thread loads exactly
//     one float4 from each operand per k-step.
//     (Luitjens, "Increase Performance with Vectorized Memory Access", 2013.)
//
//  2. **A is staged transposed** (`As[BK][BM]` rather than `As[BM][BK]`).  The
//     inner loop needs a *column* of the A tile -- 8 consecutive rows for a
//     fixed k.  Transposing on the way into shared memory turns that column
//     into a contiguous run, so it can be read with two float4 loads and is
//     bank-conflict-free.  The transpose itself is free: it happens during the
//     shared-memory store that had to occur anyway.
//
//  3. **Edge handling.** Global loads are predicated and zero-filled when a
//     tile hangs off the edge of the matrix, and stores are predicated, so the
//     kernel is correct for any M, N, K -- the vectorised load is used only
//     when the whole float4 is in range, with a scalar tail otherwise.  No
//     separate "clean-up" kernel is needed.
//
// Epilogue fuses `alpha` and a broadcast bias row.  TRANS_B=true reads B as
// [N, K] -- the nn.Linear weight layout used by every projection in the model.
//
// References:
//   - Volkov & Demmel, "Benchmarking GPUs to Tune Dense Linear Algebra", SC'08
//     (the register-blocking argument, in its original form).
//   - NVIDIA CUTLASS design docs: "Efficient GEMM in CUDA" (the
//     global -> shared -> register -> accumulator hierarchy used verbatim here).
//   - S. Boehm, "How to Optimize a CUDA Matmul Kernel", 2022 (a step-by-step
//     derivation of exactly this configuration).
// ===========================================================================
template <bool TRANS_B>
__global__ __launch_bounds__(256) void sgemm_rt_kernel(
    const float *__restrict__ A, const float *__restrict__ B,
    const float *__restrict__ bias, float *__restrict__ C, int M, int N, int K,
    float alpha) {
  constexpr int BM = 128, BN = 128, BK = 8, TM = 8, TN = 8;
  __shared__ float As[BK][BM];      // transposed A tile
  __shared__ float Bs[BK][BN];

  const int tid = threadIdx.x;
  const int block_row = blockIdx.y * BM;
  const int block_col = blockIdx.x * BN;
  const int thread_row = (tid / 16) * TM;   // 16x16 threads, 8x8 each
  const int thread_col = (tid % 16) * TN;

  // load-index decomposition: 256 threads x float4 == 1024 == BM*BK == BN*BK
  const int a_row = tid >> 1, a_col = (tid & 1) * 4;     // 128 rows x 8 cols
  const int b_row = tid >> 5, b_col = (tid & 31) * 4;    // 8 rows x 128 cols
  const int bt_row = tid >> 1, bt_col = (tid & 1) * 4;   // TRANS_B: 128 n x 8 k

  float acc[TM][TN] = {0.f};
  float a_frag[TM], b_frag[TN];

  for (int kt = 0; kt < K; kt += BK) {
    // ---- stage A[BM][BK] into As[BK][BM] (transposed) ----
    {
      const int gr = block_row + a_row, gk = kt + a_col;
      float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
      if (gr < M) a = ldg4(A + (long)gr * K, gk, K);
      As[a_col + 0][a_row] = a.x;
      As[a_col + 1][a_row] = a.y;
      As[a_col + 2][a_row] = a.z;
      As[a_col + 3][a_row] = a.w;
    }
    // ---- stage B ----
    if (TRANS_B) {  // B is [N, K]: read along K, store transposed to Bs[k][n]
      const int gn = block_col + bt_row, gk = kt + bt_col;
      float4 b = make_float4(0.f, 0.f, 0.f, 0.f);
      if (gn < N) b = ldg4(B + (long)gn * K, gk, K);
      Bs[bt_col + 0][bt_row] = b.x;
      Bs[bt_col + 1][bt_row] = b.y;
      Bs[bt_col + 2][bt_row] = b.z;
      Bs[bt_col + 3][bt_row] = b.w;
    } else {        // B is [K, N]: rows are already contiguous in N
      const int gk = kt + b_row, gn = block_col + b_col;
      float4 b = make_float4(0.f, 0.f, 0.f, 0.f);
      if (gk < K) b = ldg4(B + (long)gk * N, gn, N);
      FLOAT4(Bs[b_row][b_col]) = b;
    }
    __syncthreads();

    // ---- register-level outer products ----
#pragma unroll
    for (int k = 0; k < BK; ++k) {
      FLOAT4(a_frag[0]) = CFLOAT4(As[k][thread_row]);
      FLOAT4(a_frag[4]) = CFLOAT4(As[k][thread_row + 4]);
      FLOAT4(b_frag[0]) = CFLOAT4(Bs[k][thread_col]);
      FLOAT4(b_frag[4]) = CFLOAT4(Bs[k][thread_col + 4]);
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = fmaf(a_frag[i], b_frag[j], acc[i][j]);
    }
    __syncthreads();
  }

  // ---- epilogue: alpha, bias, predicated store ----
#pragma unroll
  for (int i = 0; i < TM; ++i) {
    const int r = block_row + thread_row + i;
    if (r >= M) continue;
    for (int j = 0; j < TN; ++j) {
      const int c = block_col + thread_col + j;
      if (c < N) C[(long)r * N + c] = acc[i][j] * alpha + (bias ? bias[c] : 0.f);
    }
  }
}

void launch_sgemm(const float *A, const float *B, const float *bias, float *C,
                  int M, int N, int K, bool trans_b, float alpha,
                  cudaStream_t s) {
  dim3 blk(256);
  dim3 grd(cdiv(N, 128), cdiv(M, 128));
  if (trans_b)
    sgemm_rt_kernel<true><<<grd, blk, 0, s>>>(A, B, bias, C, M, N, K, alpha);
  else
    sgemm_rt_kernel<false><<<grd, blk, 0, s>>>(A, B, bias, C, M, N, K, alpha);
  CUDA_LAST();
}

// ===========================================================================
// gemv_kernel -- skinny GEMM for autoregressive decoding
// ---------------------------------------------------------------------------
// During single-token decoding every projection has M = batch (often 1), so a
// 128x128 output tile is 99% wasted: the 128x128 kernel would launch one block
// per 128 output columns with 127/128 of its accumulators idle, and the whole
// operation is a *memory*-bound weight streaming problem (read W once, do 2
// flops per element) rather than a compute problem.
//
// Algorithm: one thread block per (row m, output column n).  The block strides
// over K with float4 loads, each thread keeping a partial dot product, then a
// block reduction (warp shuffles + one shared stage) produces C[m][n].  W is
// [N, K] so the K-walk of one output column is contiguous, and consecutive
// threads read consecutive float4s -- perfectly coalesced streaming of the
// weight matrix, which is the only thing that matters here.
//
// The dispatcher `launch_linear` picks this kernel when M <= 8 and the tiled
// kernel otherwise; the crossover is where the weight-streaming cost stops
// dominating.
//
// Reference: NVIDIA, "CUDA C++ Best Practices Guide" (coalescing); the same
// split-K-free GEMV shape used by llama.cpp / vLLM decode paths.
// ===========================================================================
__global__ void gemv_kernel(const float *__restrict__ A,
                            const float *__restrict__ B,
                            const float *__restrict__ bias,
                            float *__restrict__ C, int N, int K) {
  extern __shared__ float smem[];
  const int m = blockIdx.y, n = blockIdx.x;
  const float *a = A + (long)m * K;
  const float *b = B + (long)n * K;

  float acc = 0.f;
  for (long k = threadIdx.x * 4; k < K; k += blockDim.x * 4) {
    float4 av = ldg4(a, k, K), bv = ldg4(b, k, K);
    acc += av.x * bv.x + av.y * bv.y + av.z * bv.z + av.w * bv.w;
  }

  acc = block_reduce<false>(acc, smem);
  if (threadIdx.x == 0) C[(long)m * N + n] = acc + (bias ? bias[n] : 0.f);
}

void launch_gemv(const float *A, const float *B, const float *bias, float *C,
                 int M, int N, int K, cudaStream_t s) {
  const int blk = 128;
  dim3 grd(N, M);
  gemv_kernel<<<grd, blk, 34 * sizeof(float), s>>>(A, B, bias, C, N, K);
  CUDA_LAST();
}

void launch_linear(const float *x, const float *W, const float *bias, float *y,
                   int rows, int out_f, int in_f, cudaStream_t s) {
  if (rows <= 8)
    launch_gemv(x, W, bias, y, rows, out_f, in_f, s);
  else
    launch_sgemm(x, W, bias, y, rows, out_f, in_f, true, 1.0f, s);
}

// ===========================================================================
// hgemm_tc_kernel -- fp16 tensor-core GEMM via the WMMA API
// ---------------------------------------------------------------------------
// Every GPU since Volta carries tensor cores: fixed-function units that
// execute a whole small matrix multiply-accumulate, D = A*B + C, as a single
// warp-wide instruction (`HMMA`).  One m16n16k16 HMMA does 2*16^3 = 8192 flops
// per instruction per warp, which is why fp16 tensor-core throughput is an
// order of magnitude above fp32 CUDA-core throughput.  Modern Transformer
// inference lives entirely on these units.
//
// Algorithm (WMMA, the portable C++ interface to those instructions):
//   * one block = 4 warps computes a 64x64 output tile; each warp owns a
//     32x32 quadrant, held as a 2x2 grid of 16x16 fp32 accumulator fragments;
//   * the K dimension is walked in steps of 16; the block stages A[64][16] and
//     (because B is [N,K]) B^T as Bs[64][16] into shared memory;
//   * `wmma::load_matrix_sync` distributes a 16x16 tile across the 32 lanes of
//     a warp in the opaque, architecture-defined register layout the hardware
//     wants, `wmma::mma_sync` issues the HMMA, and `store_matrix_sync` writes
//     the fp32 accumulators back.
//   * B is loaded with the `col_major` fragment type: for a matrix_b fragment
//     col_major means element (k, n) lives at ptr[k + n*ldm], and our Bs[n][k]
//     tile with ldm = 16 is exactly that -- so the [N, K] weight layout is
//     consumed with no transpose kernel at all.
//
// Accumulation is fp32 even though the inputs are fp16: that is the standard
// mixed-precision recipe, and it is why the observed error stays at the fp16
// *input* rounding level (~1e-3 relative) rather than growing with K.
//
// Requires M, N, K to be multiples of 16 (`tc_shapes_ok`); the model falls
// back to the fp32 path otherwise.
//
// References:
//   - NVIDIA CUDA C++ Programming Guide, "Warp Matrix Functions (WMMA)".
//   - Markidis et al., "NVIDIA Tensor Core Programmability, Performance &
//     Precision", IPDPSW 2018.
//   - Micikevicius et al., "Mixed Precision Training", ICLR 2018 (fp16 storage
//     with fp32 accumulation).
// ===========================================================================
using namespace nvcuda;

__global__ __launch_bounds__(128) void hgemm_tc_kernel(
    const __half *__restrict__ A, const __half *__restrict__ B,
    const float *__restrict__ bias, float *__restrict__ C, int M, int N,
    int K) {
  constexpr int BM = 64, BN = 64, BK = 16;
  __shared__ __half As[BM][BK];
  __shared__ __half Bs[BN][BK];   // B^T tile: Bs[n][k]

  const int warp = threadIdx.x / 32;          // 0..3
  const int warp_m = (warp / 2) * 32;         // warp quadrant origin
  const int warp_n = (warp % 2) * 32;
  const int block_m = blockIdx.y * BM, block_n = blockIdx.x * BN;

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int j = 0; j < 2; ++j) wmma::fill_fragment(acc[i][j], 0.0f);

  for (int kt = 0; kt < K; kt += BK) {
    // 128 threads stage 64x16 halves for each operand: 8 elements per thread.
    for (int idx = threadIdx.x; idx < BM * BK / 8; idx += blockDim.x) {
      const int r = idx / 2, c = (idx % 2) * 8;
      *reinterpret_cast<int4 *>(&As[r][c]) =
          *reinterpret_cast<const int4 *>(&A[(long)(block_m + r) * K + kt + c]);
      *reinterpret_cast<int4 *>(&Bs[r][c]) =
          *reinterpret_cast<const int4 *>(&B[(long)(block_n + r) * K + kt + c]);
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> af;
      wmma::load_matrix_sync(af, &As[warp_m + i * 16][0], BK);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> bf;
        wmma::load_matrix_sync(bf, &Bs[warp_n + j * 16][0], BK);
        wmma::mma_sync(acc[i][j], af, bf, acc[i][j]);
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int r = block_m + warp_m + i * 16, c = block_n + warp_n + j * 16;
      wmma::store_matrix_sync(&C[(long)r * N + c], acc[i][j], N,
                              wmma::mem_row_major);
    }
  if (bias) {
    __syncthreads();
    for (int idx = threadIdx.x; idx < BM * BN; idx += blockDim.x) {
      const int r = block_m + idx / BN, c = block_n + idx % BN;
      C[(long)r * N + c] += bias[c];
    }
  }
}

bool tc_shapes_ok(int M, int N, int K) {
  return (M % 64 == 0) && (N % 64 == 0) && (K % 16 == 0);
}

void launch_hgemm_tc(const __half *A, const __half *B, const float *bias,
                     float *C, int M, int N, int K, cudaStream_t s) {
  dim3 blk(128);
  dim3 grd(cdiv(N, 64), cdiv(M, 64));
  hgemm_tc_kernel<<<grd, blk, 0, s>>>(A, B, bias, C, M, N, K);
  CUDA_LAST();
}

// Straight fp32 -> fp16 narrowing, grid-stride.  Used to feed the tensor-core
// path from fp32 activations; weights are converted once at model load.
__global__ void cast_to_half_kernel(const float *__restrict__ in,
                                    __half *__restrict__ out, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += gridDim.x * blockDim.x)
    out[i] = __float2half(in[i]);
}
void launch_cast_to_half(const float *in, __half *out, int n, cudaStream_t s) {
  int blk = 256, grd = min(cdiv(n, blk), 4096);
  cast_to_half_kernel<<<grd, blk, 0, s>>>(in, out, n);
  CUDA_LAST();
}
