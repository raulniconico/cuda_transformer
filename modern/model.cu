// model.cu -- LLaMA-style decoder-only Transformer.
//
// Per block (pre-norm, unlike the post-norm 2017 design):
//
//   h  = RMSNorm(residual) * w_attn
//   qkv = h @ W_qkv^T                       (one fused GEMM)
//   q, k, v = split(qkv); RoPE(q), RoPE(k); append k, v to the cache
//   a  = FlashAttention(q, K_cache, V_cache) (causal, grouped-query)
//   residual += a @ W_o^T
//   h  = RMSNorm(residual) * w_ffn          (fused with the add above)
//   gu = h @ W_gate_up^T                     (one fused GEMM)
//   residual += (SiLU(gate) * up) @ W_down^T
//
// and after the last layer: logits = (RMSNorm(residual) * w_final) @ E^T.
//
// Pre-norm (Xiong et al., ICML 2020) leaves an unobstructed identity path from
// the embeddings to the output, which is what lets deep stacks train without
// the learning-rate warm-up the post-norm design needs.
#include "model.h"
#include <random>
#include <algorithm>

static float *dalloc(size_t n) {
  float *p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, n * sizeof(float)));
  return p;
}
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
static __half *to_half(const float *d_src, size_t n) {
  __half *p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, n * sizeof(__half)));
  launch_cast_to_half(d_src, p, (int)n);
  return p;
}

void model_init_random(Model &m, const Config &cfg, unsigned seed) {
  m.cfg = cfg;
  std::mt19937 rng(seed);
  const int d = cfg.d_model, D = cfg.head_dim();
  const float s_in = sqrtf(2.f / d);

  m.embed = dalloc_rand((size_t)cfg.vocab * d, rng, 0.02f);
  m.final_norm = dalloc_const(d, 1.f);
  m.layers.resize(cfg.n_layers);
  const size_t cache_elems =
      (size_t)cfg.max_batch * cfg.n_kv_heads * cfg.max_seq * D;
  for (auto &L : m.layers) {
    L.attn_norm = dalloc_const(d, 1.f);
    L.ffn_norm = dalloc_const(d, 1.f);
    L.wqkv = dalloc_rand((size_t)cfg.qkv_out() * d, rng, s_in);
    L.wo = dalloc_rand((size_t)d * d, rng, s_in);
    L.w_gate_up = dalloc_rand((size_t)2 * cfg.d_ff * d, rng, s_in);
    L.w_down = dalloc_rand((size_t)d * cfg.d_ff, rng, sqrtf(2.f / cfg.d_ff));
    L.k_cache = dalloc(cache_elems);
    L.v_cache = dalloc(cache_elems);
    CUDA_CHECK(cudaMemset(L.k_cache, 0, cache_elems * sizeof(float)));
    CUDA_CHECK(cudaMemset(L.v_cache, 0, cache_elems * sizeof(float)));
    if (cfg.use_tc) {
      L.wqkv_h = to_half(L.wqkv, (size_t)cfg.qkv_out() * d);
      L.wo_h = to_half(L.wo, (size_t)d * d);
      L.w_gate_up_h = to_half(L.w_gate_up, (size_t)2 * cfg.d_ff * d);
      L.w_down_h = to_half(L.w_down, (size_t)d * cfg.d_ff);
    } else {
      L.wqkv_h = L.wo_h = L.w_gate_up_h = L.w_down_h = nullptr;
    }
  }
  m.embed_h = cfg.use_tc ? to_half(m.embed, (size_t)cfg.vocab * d) : nullptr;

  const size_t BT = (size_t)cfg.max_batch * cfg.max_seq;
  Workspace &w = m.ws;
  w.residual = dalloc(BT * d); w.h = dalloc(BT * d); w.tmp = dalloc(BT * d);
  w.qkv = dalloc(BT * cfg.qkv_out());
  w.q = dalloc(BT * d); w.attn = dalloc(BT * d); w.merged = dalloc(BT * d);
  w.gate_up = dalloc(BT * 2 * cfg.d_ff);
  w.ff = dalloc(BT * cfg.d_ff);
  w.logits = dalloc((size_t)cfg.max_batch * cfg.vocab);
  CUDA_CHECK(cudaMalloc(&w.ids, BT * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&w.sample_idx, (size_t)cfg.max_batch * 64 * sizeof(int)));
  w.sample_prob = dalloc((size_t)cfg.max_batch * 64);
  if (cfg.use_tc)
    CUDA_CHECK(cudaMalloc(&w.xh, BT * std::max(d, cfg.d_ff) * sizeof(__half)));
  else
    w.xh = nullptr;
  m.cache_len = 0;
}

void model_free(Model &m) {
  for (auto &L : m.layers) {
    float *ps[] = {L.attn_norm, L.ffn_norm, L.wqkv, L.wo,
                   L.w_gate_up, L.w_down, L.k_cache, L.v_cache};
    for (float *p : ps) cudaFree(p);
    __half *hs[] = {L.wqkv_h, L.wo_h, L.w_gate_up_h, L.w_down_h};
    for (__half *p : hs) if (p) cudaFree(p);
  }
  cudaFree(m.embed); cudaFree(m.final_norm);
  if (m.embed_h) cudaFree(m.embed_h);
  Workspace &w = m.ws;
  float *ps[] = {w.residual, w.h, w.tmp, w.qkv, w.q, w.attn, w.merged,
                 w.gate_up, w.ff, w.logits, w.sample_prob};
  for (float *p : ps) cudaFree(p);
  cudaFree(w.ids); cudaFree(w.sample_idx);
  if (w.xh) cudaFree(w.xh);
}

// y[rows, out_f] = x[rows, in_f] @ W[out_f, in_f]^T
// Picks, in order: the fp16 tensor-core kernel (if enabled and the shape is a
// legal wmma tiling), the GEMV kernel (decode, rows <= 8), or the
// register-blocked SGEMM.
static void linear(Model &m, const float *x, const float *W, const __half *Wh,
                   float *y, int rows, int out_f, int in_f) {
  if (m.cfg.use_tc && Wh && tc_shapes_ok(rows, out_f, in_f)) {
    launch_cast_to_half(x, m.ws.xh, rows * in_f);
    launch_hgemm_tc(m.ws.xh, Wh, nullptr, y, rows, out_f, in_f);
  } else {
    launch_linear(x, W, nullptr, y, rows, out_f, in_f);
  }
}

void forward(Model &m, const int *d_ids, int B, int T, int pos0) {
  const Config &c = m.cfg;
  Workspace &w = m.ws;
  const int d = c.d_model, D = c.head_dim(), H = c.n_heads, Hkv = c.n_kv_heads;
  const int rows = B * T;
  const int ctx = pos0 + T;

  launch_embedding(d_ids, m.embed, w.residual, rows, d);

  for (int l = 0; l < c.n_layers; ++l) {
    LayerWeights &L = m.layers[l];
    // ---- attention ----
    if (l == 0)
      launch_rmsnorm(w.residual, L.attn_norm, w.h, rows, d, c.eps);
    // (for l > 0 the norm was already produced, fused, at the end of layer l-1)

    linear(m, w.h, L.wqkv, L.wqkv_h, w.qkv, rows, c.qkv_out(), d);
    launch_qkv_rope_cache(w.qkv, w.q, L.k_cache, L.v_cache, B, T, H, Hkv, D,
                          c.max_seq, pos0, c.rope_theta);
    if (T == 1)
      launch_flash_decode(w.q, L.k_cache, L.v_cache, w.attn, B, H, Hkv, ctx,
                          c.max_seq, D);
    else
      launch_flash_prefill(w.q, L.k_cache, L.v_cache, w.attn, B, H, Hkv, T,
                           c.max_seq, D, pos0);
    launch_merge_heads(w.attn, w.merged, B, T, H, D);
    linear(m, w.merged, L.wo, L.wo_h, w.tmp, rows, d, d);
    // residual += attn_out ; h = RMSNorm(residual) * w_ffn   (one kernel)
    launch_add_rmsnorm(w.residual, w.tmp, L.ffn_norm, w.h, rows, d, c.eps);

    // ---- SwiGLU FFN ----
    linear(m, w.h, L.w_gate_up, L.w_gate_up_h, w.gate_up, rows, 2 * c.d_ff, d);
    launch_swiglu(w.gate_up, w.ff, rows, c.d_ff);
    linear(m, w.ff, L.w_down, L.w_down_h, w.tmp, rows, d, c.d_ff);
    // residual += ffn_out ; h = RMSNorm(residual) * (next attn_norm | final)
    const float *next_norm =
        (l + 1 < c.n_layers) ? m.layers[l + 1].attn_norm : m.final_norm;
    launch_add_rmsnorm(w.residual, w.tmp, next_norm, w.h, rows, d, c.eps);
  }

  // ---- LM head, last position of each sequence only ----
  // Generation never needs the other positions' logits, and skipping them
  // turns a [B*T, vocab] GEMM into a [B, vocab] GEMV.
  for (int b = 0; b < B; ++b)
    launch_linear(w.h + (long)(b * T + T - 1) * d, m.embed, nullptr,
                  w.logits + (long)b * c.vocab, 1, c.vocab, d);
  m.cache_len = ctx;
}

std::vector<int> generate(Model &m, const std::vector<int> &prompt, int max_new,
                          int top_k, float temperature, unsigned seed) {
  const Config &c = m.cfg;
  std::mt19937 rng(seed);
  std::vector<int> out = prompt;

  // ---- prefill: the whole prompt in one pass, filling the KV cache ----
  CUDA_CHECK(cudaMemcpy(m.ws.ids, prompt.data(), prompt.size() * sizeof(int),
                        cudaMemcpyHostToDevice));
  forward(m, m.ws.ids, 1, (int)prompt.size(), 0);

  // ---- decode: one token at a time, attending to the cache ----
  std::vector<float> probs(top_k);
  std::vector<int> idx(top_k);
  for (int step = 0; step < max_new; ++step) {
    int next;
    if (top_k <= 1) {
      launch_argmax_rows(m.ws.logits, m.ws.sample_idx, 1, c.vocab);
      CUDA_CHECK(cudaMemcpy(&next, m.ws.sample_idx, sizeof(int),
                            cudaMemcpyDeviceToHost));
    } else {
      launch_topk_softmax(m.ws.logits, m.ws.sample_prob, m.ws.sample_idx, 1,
                          c.vocab, top_k, temperature);
      CUDA_CHECK(cudaMemcpy(probs.data(), m.ws.sample_prob,
                            top_k * sizeof(float), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(idx.data(), m.ws.sample_idx, top_k * sizeof(int),
                            cudaMemcpyDeviceToHost));
      std::uniform_real_distribution<float> u(0.f, 1.f);
      float r = u(rng), acc = 0.f;
      next = idx[top_k - 1];
      for (int i = 0; i < top_k; ++i) {
        acc += probs[i];
        if (r <= acc) { next = idx[i]; break; }
      }
    }
    out.push_back(next);
    if ((int)out.size() >= c.max_seq) break;
    CUDA_CHECK(cudaMemcpy(m.ws.ids, &next, sizeof(int), cudaMemcpyHostToDevice));
    forward(m, m.ws.ids, 1, 1, m.cache_len);   // T = 1: cached decode
  }
  return out;
}
