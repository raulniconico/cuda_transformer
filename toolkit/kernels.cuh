// kernels.cuh -- the kernels that are *not* library calls, plus the CUB/cuRAND
// device utilities.
//
// Everything dense goes to cuBLAS (blas.cuh).  What remains is the
// bandwidth-bound glue -- gathers, norms, activations, permutations, softmax
// and sampling -- where a library call would only add a launch.  Those kernels
// are still built out of toolkit components: CUB for every reduction and every
// sort, cuRAND for the sampling RNG.
#pragma once
#include "common.cuh"
#include <cuda_fp16.h>

#define FLOAT4(ptr) (*reinterpret_cast<float4 *>(&(ptr)))
#define CFLOAT4(ptr) (*reinterpret_cast<const float4 *>(&(ptr)))

// A position argument that can live on the host *or* on the device.
//
// The decode step is replayed from a CUDA graph, and a graph bakes its kernel
// arguments in at capture time -- so the token position cannot be an `int`
// passed per launch.  Every kernel that needs the position therefore takes
// this pair: a host value used during prefill, and a device pointer used by
// the captured decode graph, where the position is a counter the graph itself
// increments.
struct Pos {
  int host = 0;
  const int *dev = nullptr;          // if set, read *dev instead of `host`
  __device__ __forceinline__ int get() const { return dev ? *dev : host; }
};
static inline Pos pos_host(int v) { Pos p; p.host = v; p.dev = nullptr; return p; }
static inline Pos pos_dev(const int *d) { Pos p; p.host = 0; p.dev = d; return p; }

// ------------------------------- norm.cu -----------------------------------
void launch_rmsnorm(const float *x, const float *w, float *y, int rows,
                    int cols, float eps, cudaStream_t s = 0);
void launch_add_rmsnorm(float *residual, const float *x, const float *w,
                        float *y, int rows, int cols, float eps,
                        cudaStream_t s = 0);

// -------------------------------- attn.cu ----------------------------------
// Fused QKV split + RoPE + KV-cache write (same fusion as ../modern).
void launch_qkv_rope_cache(const float *qkv, float *q_out, float *k_cache,
                           float *v_cache, int B, int T, int H, int Hkv, int D,
                           int T_max, Pos pos0, float theta,
                           cudaStream_t s = 0);
// In-place causal softmax over the [B, H, T, ctx_stride] score matrix produced
// by cuBLAS, including the 1/sqrt(D) scale and the causal mask.
void launch_causal_softmax(float *scores, int B, int H, int T, int ctx,
                           int ctx_stride, Pos pos0, float scale,
                           cudaStream_t s = 0);

// ---------------------------- elementwise.cu -------------------------------
void launch_embedding(const int *ids, const float *table, float *out, int ntok,
                      int d_model, cudaStream_t s = 0);
void launch_merge_heads(const float *in, float *out, int B, int T, int H, int D,
                        cudaStream_t s = 0);
void launch_swiglu(const float *in, float *out, int rows, int d_ff,
                   cudaStream_t s = 0);
void launch_cast_to_half(const float *in, __half *out, int n,
                         cudaStream_t s = 0);

// ------------------------------ sampling.cu --------------------------------
// Scratch for the CUB device-wide primitives, allocated once so that nothing
// allocates inside a graph capture.
struct SampleScratch {
  void *cub = nullptr;          // CUB temporary storage
  size_t cub_bytes = 0;
  int *idx_in = nullptr;        // 0..vocab-1, filled once
  float *val_out = nullptr;     // sorted logits
  int *idx_out = nullptr;       // sorted vocabulary ids
  void *argmax = nullptr;       // cub::KeyValuePair<int,float>
  int vocab = 0;
};
void sample_scratch_init(SampleScratch &s, int vocab);
void sample_scratch_free(SampleScratch &s);

// Greedy: argmax over one row of logits, via cub::DeviceReduce::ArgMax.
void launch_argmax_token(SampleScratch &s, const float *logits, int vocab,
                         int *token_out, cudaStream_t st = 0);
// Top-k + temperature, entirely on the device: cub::DeviceRadixSort orders the
// vocabulary, then one block softmaxes the top k and draws from it with
// cuRAND.  Nothing is copied to the host, which is what lets the whole decode
// step (sample included) live inside one CUDA graph.
void launch_topk_sample(SampleScratch &s, const float *logits, int vocab,
                        int top_k, float temperature, unsigned long long seed,
                        const int *d_step, int *token_out, cudaStream_t st = 0);

// token_out -> ids[0] and out_tokens[*step]; then *step += 1.  Together with
// launch_advance_pos these two one-thread kernels are the only "control flow"
// the decode graph needs -- everything else about the step is fixed geometry.
void launch_commit_token(const int *token_out, int *ids, int *out_tokens,
                         int *step, cudaStream_t st = 0);
void launch_advance_pos(int *pos, cudaStream_t st = 0);
void launch_set_counters(int *step, int *pos, int step_v, int pos_v,
                         cudaStream_t st = 0);
