// model.h -- vanilla encoder-decoder Transformer built out of the raw kernels.
#pragma once
#include <vector>
#include "kernels.cuh"

struct Config {
  int vocab = 1024;
  int d_model = 256;
  int n_heads = 4;
  int d_ff = 1024;
  int n_layers = 2;
  int max_len = 128;
  int max_batch = 4;
  int head_dim() const { return d_model / n_heads; }
};

// Weights of one sublayer stack.  `has_cross` distinguishes a decoder layer
// (self-attn -> cross-attn -> FFN) from an encoder layer (self-attn -> FFN).
struct LayerWeights {
  // self attention
  float *wq, *wk, *wv, *wo;        // [d_model, d_model], row-major [out, in]
  float *bq, *bk, *bv, *bo;        // [d_model]
  float *ln1_g, *ln1_b;
  // cross attention (decoder only)
  float *cq, *ck, *cv, *co;
  float *cbq, *cbk, *cbv, *cbo;
  float *ln2_g, *ln2_b;
  // position-wise FFN
  float *w1, *b1;                  // [d_ff, d_model], [d_ff]
  float *w2, *b2;                  // [d_model, d_ff], [d_model]
  float *ln3_g, *ln3_b;
  bool has_cross;
};

struct Workspace {
  float *q, *k, *v;        // projections            [B*T, d_model]
  float *qh, *kh, *vh;     // head-major             [B, H, T, D]
  float *oh, *o;           // attention out          [B, H, T, D] / [B*T, d]
  float *tmp;              // sublayer output before Add & Norm
  float *scores;           // [B, H, Tq, Tk]
  float *ff;               // [B*T, d_ff]
  float *resid;            // [B*T, d_model]
  float *hidden;           // encoder memory / decoder stream
  float *enc_mem;
  float *logits;           // [B*T, vocab]
  int *ids;                // token ids on device
  int *argmax;
};

struct Model {
  Config cfg;
  float *embed;                     // [vocab, d_model], tied with the LM head
  std::vector<LayerWeights> enc, dec;
  Workspace ws;
};

void model_init_random(Model &m, const Config &cfg, unsigned seed);
void model_free(Model &m);

// Runs the encoder stack over already-embedded input, in place on ws.enc_mem.
void encoder_forward(Model &m, const int *d_src, int B, int T);
// One decoder forward over `tgt` (length Tq) attending to the encoder memory.
// Writes logits for every position into ws.logits.
void decoder_forward(Model &m, const int *d_tgt, int B, int Tq, int Tk);
// Greedy autoregressive decode; returns the generated ids (host).
std::vector<int> generate(Model &m, const std::vector<int> &src, int max_new,
                          int bos, int eos);
