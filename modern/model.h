// model.h -- a LLaMA-style decoder-only Transformer on the modern kernels.
#pragma once
#include <vector>
#include "kernels.cuh"

struct Config {
  int vocab = 8192;
  int d_model = 512;
  int n_heads = 8;
  int n_kv_heads = 2;      // GQA: n_heads must be a multiple of this
  int d_ff = 1376;         // ~ (2/3)*4*d_model, rounded to a multiple of 32
  int n_layers = 4;
  int max_seq = 512;
  int max_batch = 2;
  float rope_theta = 10000.f;
  float eps = 1e-5f;
  bool use_tc = false;     // run projections on fp16 tensor cores
  int head_dim() const { return d_model / n_heads; }
  int qkv_out() const { return (n_heads + 2 * n_kv_heads) * head_dim(); }
};

struct LayerWeights {
  float *attn_norm;        // [d_model]
  float *wqkv;             // [(H + 2*Hkv)*D, d_model]   fused QKV
  float *wo;               // [d_model, d_model]
  float *ffn_norm;         // [d_model]
  float *w_gate_up;        // [2*d_ff, d_model]          fused gate+up
  float *w_down;           // [d_model, d_ff]
  __half *wqkv_h, *wo_h, *w_gate_up_h, *w_down_h;   // fp16 copies (use_tc)
  float *k_cache, *v_cache;   // [B, Hkv, max_seq, D]
};

struct Workspace {
  float *residual, *h, *tmp;   // [B*T, d_model]
  float *qkv;                  // [B*T, (H+2Hkv)*D]
  float *q;                    // [B, H, T, D]
  float *attn;                 // [B, H, T, D]
  float *merged;               // [B*T, d_model]
  float *gate_up;              // [B*T, 2*d_ff]
  float *ff;                   // [B*T, d_ff]
  float *logits;               // [B, vocab]  (last position only)
  __half *xh;                  // fp16 activation staging for the TC path
  int *ids;
  int *sample_idx;
  float *sample_prob;
};

struct Model {
  Config cfg;
  float *embed;                // [vocab, d_model], tied with the LM head
  __half *embed_h;
  float *final_norm;
  std::vector<LayerWeights> layers;
  Workspace ws;
  int cache_len = 0;           // tokens currently in the KV cache
};

void model_init_random(Model &m, const Config &cfg, unsigned seed);
void model_free(Model &m);

// Runs `T` tokens through the stack starting at cache position `pos0`, appends
// their K/V to the cache, and writes the logits of the LAST position of each
// sequence into ws.logits.  T == 1 takes the decode path.
void forward(Model &m, const int *d_ids, int B, int T, int pos0);

// Autoregressive generation from a prompt (batch 1).  greedy == top-k with
// k = 1; otherwise top-k sampling with temperature.
std::vector<int> generate(Model &m, const std::vector<int> &prompt, int max_new,
                          int top_k, float temperature, unsigned seed);
