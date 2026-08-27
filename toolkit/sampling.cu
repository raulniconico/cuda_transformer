// sampling.cu -- on-device token selection: CUB for the search, cuRAND for the
// draw.
//
// ../modern hand-writes a block-wide argmax and an iterative "find the k-th
// largest" top-k, then copies the k probabilities to the host and samples
// there.  That host round trip is a full device synchronisation per generated
// token, and it is what stops the decode step from being a single graph
// launch.
//
// Here the search is `cub::DeviceReduce::ArgMax` / `cub::DeviceRadixSort`, the
// draw is cuRAND's device API, and the chosen id is written to device memory
// and consumed by the next step's embedding lookup without ever touching the
// host.  Generation becomes: launch the decode graph N times, copy N ids back
// once at the end.
//
// References:
//   - NVIDIA CUB, device-wide reduction and radix sort (Merrill's
//     least-significant-digit radix sort; O(n) passes, memory bound).
//   - NVIDIA, cuRAND device API (Philox4_32-10 counter-based generator;
//     Salmon et al., "Parallel Random Numbers: As Easy as 1, 2, 3", SC11).
//   - Holtzman et al., "The Curious Case of Neural Text Degeneration",
//     ICLR 2020 (truncated sampling).
#include "kernels.cuh"
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <curand_kernel.h>

using ArgMaxPair = cub::KeyValuePair<int, float>;

__global__ void iota_kernel(int *out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = i;
}

void sample_scratch_init(SampleScratch &s, int vocab) {
  s.vocab = vocab;
  CUDA_CHECK(cudaMalloc(&s.idx_in, vocab * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&s.idx_out, vocab * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&s.val_out, vocab * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&s.argmax, sizeof(ArgMaxPair)));
  iota_kernel<<<cdiv(vocab, 256), 256>>>(s.idx_in, vocab);
  CUDA_LAST();

  // Size the CUB temporary storage once, for the larger of the two
  // primitives, and keep it for the lifetime of the model: a cudaMalloc
  // inside a stream capture would abort the capture.
  size_t n_argmax = 0, n_sort = 0;
  CUDA_CHECK(cub::DeviceReduce::ArgMax(nullptr, n_argmax, (const float *)nullptr,
                                       (ArgMaxPair *)nullptr, vocab));
  CUDA_CHECK(cub::DeviceRadixSort::SortPairsDescending(
      nullptr, n_sort, (const float *)nullptr, (float *)nullptr,
      (const int *)nullptr, (int *)nullptr, vocab));
  s.cub_bytes = n_argmax > n_sort ? n_argmax : n_sort;
  CUDA_CHECK(cudaMalloc(&s.cub, s.cub_bytes));
}

void sample_scratch_free(SampleScratch &s) {
  cudaFree(s.cub); cudaFree(s.idx_in); cudaFree(s.idx_out);
  cudaFree(s.val_out); cudaFree(s.argmax);
  s = SampleScratch{};
}

__global__ void extract_key_kernel(const ArgMaxPair *p, int *out) {
  *out = p->key;
}

void launch_argmax_token(SampleScratch &s, const float *logits, int vocab,
                         int *token_out, cudaStream_t st) {
  size_t bytes = s.cub_bytes;
  CUDA_CHECK(cub::DeviceReduce::ArgMax(s.cub, bytes, logits,
                                       (ArgMaxPair *)s.argmax, vocab, st));
  extract_key_kernel<<<1, 1, 0, st>>>((const ArgMaxPair *)s.argmax, token_out);
  CUDA_LAST();
}

// ===========================================================================
// topk_draw_kernel
// ---------------------------------------------------------------------------
// The vocabulary has already been sorted by logit (descending) by CUB, so the
// top-k set is the first k entries -- no selection pass, no k-th-largest
// search.  This kernel softmaxes those k logits at the requested temperature
// (subtracting the largest, which is entry 0, for numerical stability) and
// draws one by inverse-CDF.
//
// The RNG is seeded per token from (seed, step) with the step read from device
// memory, so a graph replay draws a *different* token each time even though
// every kernel argument is frozen.  Philox is counter-based, which is what
// makes "seed + counter" a legitimate way to get independent streams rather
// than a hack.
// ===========================================================================
__global__ void topk_draw_kernel(const float *__restrict__ vals,
                                 const int *__restrict__ idx, int k,
                                 float temperature, unsigned long long seed,
                                 const int *__restrict__ step, int *out) {
  if (threadIdx.x != 0) return;
  const float top = vals[0];
  const float inv_t = 1.f / fmaxf(temperature, 1e-6f);
  float sum = 0.f;
  for (int i = 0; i < k; ++i) sum += __expf((vals[i] - top) * inv_t);

  curandStatePhilox4_32_10_t st;
  curand_init(seed, step ? (unsigned long long)*step : 0ull, 0, &st);
  const float r = curand_uniform(&st) * sum;

  float acc = 0.f;
  int chosen = idx[k - 1];
  for (int i = 0; i < k; ++i) {
    acc += __expf((vals[i] - top) * inv_t);
    if (r <= acc) { chosen = idx[i]; break; }
  }
  *out = chosen;
}

void launch_topk_sample(SampleScratch &s, const float *logits, int vocab,
                        int top_k, float temperature, unsigned long long seed,
                        const int *d_step, int *token_out, cudaStream_t st) {
  size_t bytes = s.cub_bytes;
  CUDA_CHECK(cub::DeviceRadixSort::SortPairsDescending(
      s.cub, bytes, logits, s.val_out, s.idx_in, s.idx_out, vocab, 0,
      sizeof(float) * 8, st));
  topk_draw_kernel<<<1, 32, 0, st>>>(s.val_out, s.idx_out, min(top_k, vocab),
                                     temperature, seed, d_step, token_out);
  CUDA_LAST();
}

__global__ void commit_token_kernel(const int *tok, int *ids, int *out_tokens,
                                    int *step) {
  const int t = *tok;
  ids[0] = t;                       // input of the next forward
  if (out_tokens) out_tokens[*step] = t;
  *step += 1;
}

void launch_commit_token(const int *token_out, int *ids, int *out_tokens,
                         int *step, cudaStream_t st) {
  commit_token_kernel<<<1, 1, 0, st>>>(token_out, ids, out_tokens, step);
  CUDA_LAST();
}

__global__ void advance_pos_kernel(int *pos) { *pos += 1; }

void launch_advance_pos(int *pos, cudaStream_t st) {
  advance_pos_kernel<<<1, 1, 0, st>>>(pos);
  CUDA_LAST();
}

__global__ void set_counters_kernel(int *step, int *pos, int a, int b) {
  *step = a;
  *pos = b;
}

void launch_set_counters(int *step, int *pos, int step_v, int pos_v,
                         cudaStream_t st) {
  set_counters_kernel<<<1, 1, 0, st>>>(step, pos, step_v, pos_v);
  CUDA_LAST();
}
