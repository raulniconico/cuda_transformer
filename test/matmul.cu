// matmul.cu -- naive one-output-per-thread SGEMM, C[M,N] = A[M,K] @ B[K,N].
//
// The baseline every other GEMM in this repo is measured against: each thread
// walks the whole K dimension for a single output element.  A's row is
// broadcast across the threads of a warp and B's column index is contiguous in
// threadIdx.x, so the B loads coalesce and the A loads are served by L1 -- which
// is why this kernel is not as slow as it looks (~1.13 TFLOP/s here, see
// ../vanilla/TECHNICAL_REPORT.md, where the textbook shared-memory tiled kernel
// is *slower* than it).
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cuda_runtime.h>

// Every CUDA call can fail, and the ones that fail silently are the expensive
// ones: a bad launch config leaves d_C holding whatever was there before, and
// the program prints a wrong answer with no error anywhere.  This is the same
// macro ../modern/common.cuh uses.
#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err_ = (call);                                             \
        if (err_ != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA error %s at %s:%d -- %s\n",                  \
                    cudaGetErrorName(err_), __FILE__, __LINE__,                \
                    cudaGetErrorString(err_));                                 \
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)

__global__ void matmul_naive(float* C, const float* A, const float* B,
                             int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; k++) {
            sum += A[row * K + k] * B[k * N + col];
        }
        C[row * N + col] = sum;   // once, after the loop -- braces so it reads that way
    }
}

int main() {
    // shape of the matrices
    const int M = 1024, N = 1024, K = 1024;

    // size of A, B, C.  The (size_t) cast matters: M * K is int arithmetic and
    // overflows past ~46000^2, long before the allocation would fail.
    size_t bytes_A = (size_t)M * K * sizeof(float),
           bytes_B = (size_t)K * N * sizeof(float),
           bytes_C = (size_t)M * N * sizeof(float);

    // allocate memory for A, B, C on the host
    float *h_A = (float*)malloc(bytes_A),
          *h_B = (float*)malloc(bytes_B),
          *h_C = (float*)malloc(bytes_C);
    if (!h_A || !h_B || !h_C) {
        fprintf(stderr, "host allocation failed\n");
        return EXIT_FAILURE;
    }
    // all ones, so every element of C must come out as exactly K
    for (int i = 0; i < M * K; i++) h_A[i] = 1.0f;
    for (int i = 0; i < K * N; i++) h_B[i] = 1.0f;

    ///////////////////////////   I. Allocate memory on GPU
    float *d_A, *d_B, *d_C;

    CUDA_CHECK(cudaMalloc(&d_A, bytes_A));
    CUDA_CHECK(cudaMalloc(&d_B, bytes_B));
    CUDA_CHECK(cudaMalloc(&d_C, bytes_C));

    ///////////////////////////   II. Copy from Host
    CUDA_CHECK(cudaMemcpy(d_A, h_A, bytes_A, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, bytes_B, cudaMemcpyHostToDevice));

    ///////////////////////////   III. Run Kernel
    dim3 threadsPerBlock(16, 16), numBlocks((N + 15) / 16, (M + 15) / 16);
    matmul_naive<<<numBlocks, threadsPerBlock>>>(d_C, d_A, d_B, M, N, K);
    // a launch failure is reported here, not by the launch itself
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    ///////////////////////////   IV. Copy result to Host
    CUDA_CHECK(cudaMemcpy(h_C, d_C, bytes_C, cudaMemcpyDeviceToHost));

    ///////////////////////////   V. Check the result
    // 1024 additions of 1.0 are exact in fp32, so this can be an equality test.
    double worst = 0.0;
    for (size_t i = 0; i < (size_t)M * N; i++) {
        double err = fabs((double)h_C[i] - (double)K);
        if (err > worst) worst = err;
    }
    printf("matmul_naive %dx%dx%d : max abs err = %.1f   %s\n",
           M, N, K, worst, worst == 0.0 ? "PASS" : "FAIL");

    ///////////////////////////   VI. Release memory
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    free(h_A); free(h_B); free(h_C);

    return worst == 0.0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
