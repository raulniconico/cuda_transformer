// model.cu -- wiring the kernels into the encoder-decoder Transformer of
// Vaswani et al. (2017), "Attention Is All You Need".
//
// Layer shapes follow the paper exactly:
//   encoder layer: LN(x + SelfAttn(x))            -> LN(x + FFN(x))
//   decoder layer: LN(x + MaskedSelfAttn(x))      -> LN(x + CrossAttn(x, mem))
//                                                 -> LN(x + FFN(x))
// i.e. *post*-norm residual blocks, which is what the original paper used.
// (Pre-norm, as in the modern/ folder, came later -- Xiong et al., "On Layer
// Normalization in the Transformer Architecture", ICML 2020.)
#include "model.h"
#include <random>
#include <cstring>

// --------------------------------------------------------------------------
// allocation / initialisation
// --------------------------------------------------------------------------
static float *dalloc(size_t n) {
  float *p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, n * sizeof(float)));
  return p;
}

// Xavier/Glorot-ish normal init on the host, then a single H2D copy.
static float *dalloc_rand(size_t n, std::mt19937 &rng, float std) {
  std::normal_distribution<float> nd(0.f, std);
  std::vector<float> h(n);
  for (auto &v : h) v = nd(rng);
  float *p = dalloc(n);
  CUDA_CHECK(cudaMemcpy(p, h.data(), n * sizeof(float), cudaMemcpyHostToDevice));
  return p;
}
static float *dalloc_const(size_t n, float c) {
  std::vector<float> h(n, c);
  float *p = dalloc(n);
  CUDA_CHECK(cudaMemcpy(p, h.data(), n * sizeof(float), cudaMemcpyHostToDevice));
  return p;
}

static void init_layer(LayerWeights &w, const Config &c, bool cross,
                       std::mt19937 &rng) {
  const float sa = sqrtf(2.f / (c.d_model + c.d_model));
  const float sf = sqrtf(2.f / (c.d_model + c.d_ff));
  size_t dd = (size_t)c.d_model * c.d_model;
  w.wq = dalloc_rand(dd, rng, sa); w.wk = dalloc_rand(dd, rng, sa);
  w.wv = dalloc_rand(dd, rng, sa); w.wo = dalloc_rand(dd, rng, sa);
  w.bq = dalloc_const(c.d_model, 0.f); w.bk = dalloc_const(c.d_model, 0.f);
  w.bv = dalloc_const(c.d_model, 0.f); w.bo = dalloc_const(c.d_model, 0.f);
  w.ln1_g = dalloc_const(c.d_model, 1.f); w.ln1_b = dalloc_const(c.d_model, 0.f);
  w.has_cross = cross;
  if (cross) {
    w.cq = dalloc_rand(dd, rng, sa); w.ck = dalloc_rand(dd, rng, sa);
    w.cv = dalloc_rand(dd, rng, sa); w.co = dalloc_rand(dd, rng, sa);
    w.cbq = dalloc_const(c.d_model, 0.f); w.cbk = dalloc_const(c.d_model, 0.f);
    w.cbv = dalloc_const(c.d_model, 0.f); w.cbo = dalloc_const(c.d_model, 0.f);
    w.ln2_g = dalloc_const(c.d_model, 1.f);
    w.ln2_b = dalloc_const(c.d_model, 0.f);
  } else {
    w.cq = w.ck = w.cv = w.co = nullptr;
    w.cbq = w.cbk = w.cbv = w.cbo = nullptr;
    w.ln2_g = w.ln2_b = nullptr;
  }
  w.w1 = dalloc_rand((size_t)c.d_ff * c.d_model, rng, sf);
  w.b1 = dalloc_const(c.d_ff, 0.f);
  w.w2 = dalloc_rand((size_t)c.d_model * c.d_ff, rng, sf);
  w.b2 = dalloc_const(c.d_model, 0.f);
  w.ln3_g = dalloc_const(c.d_model, 1.f);
  w.ln3_b = dalloc_const(c.d_model, 0.f);
}

void model_init_random(Model &m, const Config &cfg, unsigned seed) {
  m.cfg = cfg;
  std::mt19937 rng(seed);
  m.embed = dalloc_rand((size_t)cfg.vocab * cfg.d_model, rng, 0.02f);
  m.enc.resize(cfg.n_layers);
  m.dec.resize(cfg.n_layers);
  for (int i = 0; i < cfg.n_layers; ++i) init_layer(m.enc[i], cfg, false, rng);
  for (int i = 0; i < cfg.n_layers; ++i) init_layer(m.dec[i], cfg, true, rng);

  const size_t BT = (size_t)cfg.max_batch * cfg.max_len;
  const size_t act = BT * cfg.d_model;
  Workspace &w = m.ws;
  w.q = dalloc(act); w.k = dalloc(act); w.v = dalloc(act);
  w.qh = dalloc(act); w.kh = dalloc(act); w.vh = dalloc(act);
  w.oh = dalloc(act); w.o = dalloc(act); w.tmp = dalloc(act);
  w.resid = dalloc(act); w.hidden = dalloc(act); w.enc_mem = dalloc(act);
  w.scores = dalloc((size_t)cfg.max_batch * cfg.n_heads * cfg.max_len * cfg.max_len);
  w.ff = dalloc(BT * cfg.d_ff);
  w.logits = dalloc(BT * cfg.vocab);
  CUDA_CHECK(cudaMalloc(&w.ids, BT * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&w.argmax, BT * sizeof(int)));
}

static void free_layer(LayerWeights &w) {
  float *ps[] = {w.wq, w.wk, w.wv, w.wo, w.bq, w.bk, w.bv, w.bo, w.ln1_g,
                 w.ln1_b, w.cq, w.ck, w.cv, w.co, w.cbq, w.cbk, w.cbv, w.cbo,
                 w.ln2_g, w.ln2_b, w.w1, w.b1, w.w2, w.b2, w.ln3_g, w.ln3_b};
  for (float *p : ps) if (p) cudaFree(p);
}

void model_free(Model &m) {
  for (auto &l : m.enc) free_layer(l);
  for (auto &l : m.dec) free_layer(l);
  cudaFree(m.embed);
  Workspace &w = m.ws;
  float *ps[] = {w.q, w.k, w.v, w.qh, w.kh, w.vh, w.oh, w.o, w.tmp,
                 w.resid, w.hidden, w.enc_mem, w.scores, w.ff, w.logits};
  for (float *p : ps) cudaFree(p);
  cudaFree(w.ids); cudaFree(w.argmax);
}

// --------------------------------------------------------------------------
// building blocks
// --------------------------------------------------------------------------
// y[rows, out_f] = x[rows, in_f] @ W[out_f, in_f]^T + b   (nn.Linear layout)
static void linear(const float *x, const float *W, const float *b, float *y,
                   int rows, int out_f, int in_f) {
  launch_gemm(x, W, b, y, /*batch=*/1, rows, out_f, in_f, 0, 0, 0,
              /*trans_b=*/true, 1.0f);
}

// One attention sublayer: project -> split heads -> SDPA -> merge -> project.
// `xq` supplies the queries, `xkv` the keys/values (they are the same tensor
// for self-attention and differ for encoder-decoder cross-attention).
static void attention_sublayer(Model &m, const LayerWeights &w, bool cross,
                               const float *xq, const float *xkv, float *out,
                               int B, int Tq, int Tk, bool causal) {
  const Config &c = m.cfg;
  Workspace &s = m.ws;
  const int H = c.n_heads, D = c.head_dim();
  const float *Wq = cross ? w.cq : w.wq, *Wk = cross ? w.ck : w.wk;
  const float *Wv = cross ? w.cv : w.wv, *Wo = cross ? w.co : w.wo;
  const float *bq = cross ? w.cbq : w.bq, *bk = cross ? w.cbk : w.bk;
  const float *bv = cross ? w.cbv : w.bv, *bo = cross ? w.cbo : w.bo;

  linear(xq, Wq, bq, s.q, B * Tq, c.d_model, c.d_model);
  linear(xkv, Wk, bk, s.k, B * Tk, c.d_model, c.d_model);
  linear(xkv, Wv, bv, s.v, B * Tk, c.d_model, c.d_model);

  launch_split_heads(s.q, s.qh, B, Tq, H, D);
  launch_split_heads(s.k, s.kh, B, Tk, H, D);
  launch_split_heads(s.v, s.vh, B, Tk, H, D);

  multi_head_attention(s.qh, s.kh, s.vh, s.oh, s.scores, B, H, Tq, Tk, D,
                       causal, /*valid_k=*/0);

  launch_merge_heads(s.oh, s.o, B, Tq, H, D);
  linear(s.o, Wo, bo, out, B * Tq, c.d_model, c.d_model);
}

// Add & Norm:  x <- LayerNorm(x + sublayer_out)
static void add_and_norm(float *x, const float *sub, const float *g,
                         const float *b, int rows, int cols) {
  // reuse `sub` as the accumulator: sub += x, then normalise back into x.
  launch_add_residual(const_cast<float *>(sub), x, rows * cols);
  launch_layernorm(sub, g, b, x, rows, cols, 1e-5f);
}

static void ffn_sublayer(Model &m, const LayerWeights &w, const float *x,
                         float *out, int rows) {
  const Config &c = m.cfg;
  linear(x, w.w1, w.b1, m.ws.ff, rows, c.d_ff, c.d_model);   // x W1 + b1
  launch_relu(m.ws.ff, rows * c.d_ff);                       // max(0, .)
  linear(m.ws.ff, w.w2, w.b2, out, rows, c.d_model, c.d_ff); // . W2 + b2
}

// --------------------------------------------------------------------------
// stacks
// --------------------------------------------------------------------------
void encoder_forward(Model &m, const int *d_src, int B, int T) {
  const Config &c = m.cfg;
  Workspace &s = m.ws;
  float *x = s.enc_mem;
  launch_embedding(d_src, m.embed, x, B * T, c.d_model, sqrtf((float)c.d_model));
  launch_add_sinusoidal_pe(x, B, T, c.d_model, 0);

  for (int l = 0; l < c.n_layers; ++l) {
    attention_sublayer(m, m.enc[l], false, x, x, s.tmp, B, T, T, false);
    add_and_norm(x, s.tmp, m.enc[l].ln1_g, m.enc[l].ln1_b, B * T, c.d_model);
    ffn_sublayer(m, m.enc[l], x, s.tmp, B * T);
    add_and_norm(x, s.tmp, m.enc[l].ln3_g, m.enc[l].ln3_b, B * T, c.d_model);
  }
}

void decoder_forward(Model &m, const int *d_tgt, int B, int Tq, int Tk) {
  const Config &c = m.cfg;
  Workspace &s = m.ws;
  float *x = s.hidden;
  launch_embedding(d_tgt, m.embed, x, B * Tq, c.d_model, sqrtf((float)c.d_model));
  launch_add_sinusoidal_pe(x, B, Tq, c.d_model, 0);

  for (int l = 0; l < c.n_layers; ++l) {
    const LayerWeights &w = m.dec[l];
    attention_sublayer(m, w, false, x, x, s.tmp, B, Tq, Tq, /*causal=*/true);
    add_and_norm(x, s.tmp, w.ln1_g, w.ln1_b, B * Tq, c.d_model);
    attention_sublayer(m, w, true, x, s.enc_mem, s.tmp, B, Tq, Tk, false);
    add_and_norm(x, s.tmp, w.ln2_g, w.ln2_b, B * Tq, c.d_model);
    ffn_sublayer(m, w, x, s.tmp, B * Tq);
    add_and_norm(x, s.tmp, w.ln3_g, w.ln3_b, B * Tq, c.d_model);
  }
  // Output head, weight-tied with the embedding table (Vaswani et al. sec 3.4):
  // logits = x @ E^T, E is [vocab, d_model] so this is the trans_b GEMM again.
  linear(x, m.embed, nullptr, s.logits, B * Tq, c.vocab, c.d_model);
}

// --------------------------------------------------------------------------
// greedy decoding
// --------------------------------------------------------------------------
// No KV cache: every step re-runs the decoder over the whole prefix, which is
// the O(T^2) per-step behaviour the original formulation implies.  The modern/
// implementation replaces this with an O(T) cached decode.
std::vector<int> generate(Model &m, const std::vector<int> &src, int max_new,
                          int bos, int eos) {
  const int T = (int)src.size();
  CUDA_CHECK(cudaMemcpy(m.ws.ids, src.data(), T * sizeof(int),
                        cudaMemcpyHostToDevice));
  encoder_forward(m, m.ws.ids, 1, T);

  std::vector<int> out{bos};
  int *d_tgt = nullptr;
  CUDA_CHECK(cudaMalloc(&d_tgt, m.cfg.max_len * sizeof(int)));
  for (int step = 0; step < max_new; ++step) {
    const int Tq = (int)out.size();
    if (Tq >= m.cfg.max_len) break;
    CUDA_CHECK(cudaMemcpy(d_tgt, out.data(), Tq * sizeof(int),
                          cudaMemcpyHostToDevice));
    decoder_forward(m, d_tgt, 1, Tq, T);
    // only the last position's logits matter for the next token
    launch_argmax_rows(m.ws.logits + (long)(Tq - 1) * m.cfg.vocab, m.ws.argmax,
                       1, m.cfg.vocab);
    int nxt = 0;
    CUDA_CHECK(cudaMemcpy(&nxt, m.ws.argmax, sizeof(int), cudaMemcpyDeviceToHost));
    out.push_back(nxt);
    if (nxt == eos) break;
  }
  cudaFree(d_tgt);
  return out;
}
