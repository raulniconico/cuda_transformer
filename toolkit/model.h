// model.h -- the same LLaMA-style decoder-only Transformer as ../modern,
// built on the CUDA Toolkit libraries instead of hand-written kernels.
#pragma once
#include <vector>
#include <utility>
#include "kernels.cuh"
#include "blas.cuh"

struct Config {
  int vocab = 8192;
  int d_model = 512;
  int n_heads = 8;
  int n_kv_heads = 2;      // GQA: n_heads must be a multiple of this
  int d_ff = 1376;
  int n_layers = 4;
  int max_seq = 512;
  int max_batch = 2;
  float rope_theta = 10000.f;
  float eps = 1e-5f;
  Prec prec = Prec::FP32;
  bool use_graph = true;   // replay the decode step from a CUDA graph
  int head_dim() const { return d_model / n_heads; }
  int qkv_out() const { return (n_heads + 2 * n_kv_heads) * head_dim(); }
};

struct LayerWeights {
  float *attn_norm, *wqkv, *wo, *ffn_norm, *w_gate_up, *w_down;
  __half *wqkv_h, *wo_h, *w_gate_up_h, *w_down_h;
  float *k_cache, *v_cache;   // [B, Hkv, max_seq, D]
  // Device pointer arrays for the batch-1 decode attention (see blas.cuh).
  const void **k_ptrs = nullptr, **v_ptrs = nullptr;
  AttnPtrs dec_scores, dec_apply;
};

struct Workspace {
  float *residual, *h, *tmp;
  float *qkv, *q, *attn, *merged, *gate_up, *ff, *logits;
  float *scores;               // [B, H, T, ctx] -- materialised, unlike flash
  __half *xh;
  int *ids;
  int *d_pos;                  // KV-cache length, incremented on device
  int *d_step;                 // decode step counter, incremented on device
  int *d_token;                // token chosen by the sampler
  int *d_out;                  // generated ids, written on device
  // Pointer arrays for the workspace side of the decode attention GEMMs.
  const void **q_ptrs = nullptr, **p_ptrs = nullptr;
  void **s_ptrs = nullptr, **o_ptrs = nullptr;
};

struct Model {
  Config cfg;
  Blas blas;
  SampleScratch sampler;
  float *embed;
  __half *embed_h;
  float *final_norm;
  std::vector<LayerWeights> layers;
  Workspace ws;
  int cache_len = 0;
  cudaStream_t stream = nullptr;
  // One instantiated decode graph per context bucket (see model.cu).
  std::vector<std::pair<int, cudaGraphExec_t>> graphs;
};

void model_init_random(Model &m, const Config &cfg, unsigned seed);
void model_free(Model &m);

// Runs `T` tokens starting at cache position `pos0` and writes the logits of
// the last position of each sequence to ws.logits.  Host-side positions; used
// for prefill and for the benchmarks.
void forward(Model &m, const int *d_ids, int B, int T, int pos0);
void model_sync(Model &m);   // wait for the model's stream

std::vector<int> generate(Model &m, const std::vector<int> &prompt, int max_new,
                          int top_k, float temperature, unsigned seed);
