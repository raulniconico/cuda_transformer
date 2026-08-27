// model.cu -- the LLaMA-style block, the KV cache, and the CUDA-graph decode.
//
// The per-block math is identical to ../modern/model.cu:
//
//   h  = RMSNorm(residual) * w_attn
//   qkv = h @ W_qkv^T                       (one fused GEMM)
//   q, k, v = split(qkv); RoPE(q), RoPE(k); append k, v to the cache
//   s  = q @ K^T / sqrt(D);  p = causal_softmax(s);  a = p @ V
//   residual += a @ W_o^T
//   h  = RMSNorm(residual) * w_ffn          (fused with the add above)
//   residual += (SiLU(gate) * up) @ W_down^T
//
// Two things are different, and both are the point of this folder:
//
//   1. Every GEMM above -- QKV, the two attention products, the output
//      projection, gate/up, down, and the LM head -- is a cuBLAS call.
//   2. The decode step (T = 1) is captured once into a **CUDA graph** and
//      replayed.  A decode step is ~13 launches per layer of a few
//      microseconds each, so at 4 layers the CPU-side launch cost is a
//      significant fraction of the step.  A graph submits the whole DAG with
//      one launch, and because sampling also runs on the device (sampling.cu)
//      there is no host synchronisation anywhere in the loop.
//      Reference: NVIDIA, "Getting Started with CUDA Graphs" (Gray, 2019).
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

  CUDA_CHECK(cudaStreamCreate(&m.stream));
  blas_init(m.blas, cfg.prec, m.stream);
  sample_scratch_init(m.sampler, cfg.vocab);

  m.embed = dalloc_rand((size_t)cfg.vocab * d, rng, 0.02f);
  m.final_norm = dalloc_const(d, 1.f);
  m.layers.resize(cfg.n_layers);
  const size_t cache_elems =
      (size_t)cfg.max_batch * cfg.n_kv_heads * cfg.max_seq * D;
  const bool fp16 = cfg.prec == Prec::FP16;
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
    if (fp16) {
      L.wqkv_h = to_half(L.wqkv, (size_t)cfg.qkv_out() * d);
      L.wo_h = to_half(L.wo, (size_t)d * d);
      L.w_gate_up_h = to_half(L.w_gate_up, (size_t)2 * cfg.d_ff * d);
      L.w_down_h = to_half(L.w_down, (size_t)d * cfg.d_ff);
    } else {
      L.wqkv_h = L.wo_h = L.w_gate_up_h = L.w_down_h = nullptr;
    }
  }
  m.embed_h = fp16 ? to_half(m.embed, (size_t)cfg.vocab * d) : nullptr;

  const size_t BT = (size_t)cfg.max_batch * cfg.max_seq;
  Workspace &w = m.ws;
  w.residual = dalloc(BT * d); w.h = dalloc(BT * d); w.tmp = dalloc(BT * d);
  w.qkv = dalloc(BT * cfg.qkv_out());
  w.q = dalloc(BT * d); w.attn = dalloc(BT * d); w.merged = dalloc(BT * d);
  w.gate_up = dalloc(BT * 2 * cfg.d_ff);
  w.ff = dalloc(BT * cfg.d_ff);
  w.logits = dalloc((size_t)cfg.max_batch * cfg.vocab);
  // The materialised score matrix: [B, H, T, ctx].  This is the memory
  // FlashAttention does not spend -- 16 MB at these settings.
  w.scores = dalloc((size_t)cfg.max_batch * cfg.n_heads * cfg.max_seq *
                    cfg.max_seq);
  CUDA_CHECK(cudaMalloc(&w.ids, BT * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&w.d_pos, sizeof(int)));
  CUDA_CHECK(cudaMalloc(&w.d_step, sizeof(int)));
  CUDA_CHECK(cudaMalloc(&w.d_token, sizeof(int)));
  CUDA_CHECK(cudaMalloc(&w.d_out, cfg.max_seq * sizeof(int)));
  if (fp16)
    CUDA_CHECK(cudaMalloc(&w.xh, BT * std::max(d, cfg.d_ff) * sizeof(__half)));
  else
    w.xh = nullptr;
  // ---- pointer arrays for the batch-1 decode attention ----
  //
  // One entry per query head: q and the output sit at head stride D (T = 1),
  // the score row at the fixed stride max_seq, and the K/V entries repeat the
  // group's cache head H/Hkv times -- which is the whole of grouped-query
  // attention, expressed as data instead of as a loop over cuBLAS calls.
  {
    const int H = cfg.n_heads, Hkv = cfg.n_kv_heads, group = H / Hkv;
    std::vector<const void *> hq(H), hp(H);
    std::vector<void *> hs(H), ho(H);
    for (int h = 0; h < H; ++h) {
      hq[h] = w.q + (size_t)h * D;
      hs[h] = w.scores + (size_t)h * cfg.max_seq;
      hp[h] = w.scores + (size_t)h * cfg.max_seq;
      ho[h] = w.attn + (size_t)h * D;
    }
    auto up_c = [&](const std::vector<const void *> &v) {
      const void **p;
      CUDA_CHECK(cudaMalloc(&p, v.size() * sizeof(void *)));
      CUDA_CHECK(cudaMemcpy(p, v.data(), v.size() * sizeof(void *),
                            cudaMemcpyHostToDevice));
      return p;
    };
    auto up_m = [&](const std::vector<void *> &v) {
      void **p;
      CUDA_CHECK(cudaMalloc(&p, v.size() * sizeof(void *)));
      CUDA_CHECK(cudaMemcpy(p, v.data(), v.size() * sizeof(void *),
                            cudaMemcpyHostToDevice));
      return p;
    };
    w.q_ptrs = up_c(hq); w.p_ptrs = up_c(hp);
    w.s_ptrs = up_m(hs); w.o_ptrs = up_m(ho);
    for (auto &L : m.layers) {
      std::vector<const void *> hk(H), hv(H);
      for (int h = 0; h < H; ++h) {
        hk[h] = L.k_cache + (size_t)(h / group) * cfg.max_seq * D;
        hv[h] = L.v_cache + (size_t)(h / group) * cfg.max_seq * D;
      }
      L.k_ptrs = up_c(hk); L.v_ptrs = up_c(hv);
      L.dec_scores = AttnPtrs{L.k_ptrs, w.q_ptrs, w.s_ptrs, H};
      L.dec_apply = AttnPtrs{L.v_ptrs, w.p_ptrs, w.o_ptrs, H};
    }
  }

  m.cache_len = 0;
  CUDA_CHECK(cudaDeviceSynchronize());
}

void model_free(Model &m) {
  for (auto &g : m.graphs) cudaGraphExecDestroy(g.second);
  m.graphs.clear();
  for (auto &L : m.layers) {
    float *ps[] = {L.attn_norm, L.ffn_norm, L.wqkv, L.wo,
                   L.w_gate_up, L.w_down, L.k_cache, L.v_cache};
    for (float *p : ps) cudaFree(p);
    __half *hs[] = {L.wqkv_h, L.wo_h, L.w_gate_up_h, L.w_down_h};
    for (__half *p : hs) if (p) cudaFree(p);
    cudaFree(L.k_ptrs); cudaFree(L.v_ptrs);
  }
  cudaFree(m.embed); cudaFree(m.final_norm);
  if (m.embed_h) cudaFree(m.embed_h);
  Workspace &w = m.ws;
  float *ps[] = {w.residual, w.h, w.tmp, w.qkv, w.q, w.attn, w.merged,
                 w.gate_up, w.ff, w.logits, w.scores};
  for (float *p : ps) cudaFree(p);
  cudaFree(w.ids); cudaFree(w.d_pos); cudaFree(w.d_step); cudaFree(w.d_token);
  cudaFree(w.d_out);
  cudaFree(w.q_ptrs); cudaFree(w.p_ptrs); cudaFree(w.s_ptrs); cudaFree(w.o_ptrs);
  if (w.xh) cudaFree(w.xh);
  sample_scratch_free(m.sampler);
  blas_destroy(m.blas);
  if (m.stream) cudaStreamDestroy(m.stream);
}

// ---------------------------------------------------------------------------
// One forward pass, stream-relative and capture-safe.
//
// `pos0` may be a host value (prefill) or a device counter (captured decode).
// `ctx_cols` is how many key columns the attention GEMMs cover.  During decode
// it is rounded up to a bucket so that the graph stays valid for a range of
// context lengths -- the softmax masks everything past the true length, and
// the cache is zero-initialised, so the padded columns contribute nothing.
// ---------------------------------------------------------------------------
static void forward_impl(Model &m, const int *d_ids, int B, int T, Pos pos0,
                         int ctx_cols, cudaStream_t s) {
  const Config &c = m.cfg;
  Workspace &w = m.ws;
  const int d = c.d_model, D = c.head_dim(), H = c.n_heads, Hkv = c.n_kv_heads;
  const int rows = B * T;
  const float scale = 1.f / sqrtf((float)D);

  blas_set_stream(m.blas, s);
  launch_embedding(d_ids, m.embed, w.residual, rows, d, s);

  for (int l = 0; l < c.n_layers; ++l) {
    LayerWeights &L = m.layers[l];
    if (l == 0) launch_rmsnorm(w.residual, L.attn_norm, w.h, rows, d, c.eps, s);

    blas_linear(m.blas, w.h, L.wqkv, L.wqkv_h, w.xh, w.qkv, rows, c.qkv_out(), d);
    launch_qkv_rope_cache(w.qkv, w.q, L.k_cache, L.v_cache, B, T, H, Hkv, D,
                          c.max_seq, pos0, c.rope_theta, s);

    // Decode (a single query, batch 1) goes through the pointer-array form:
    // one launch per product instead of one per (batch, KV head).
    const bool decode = (T == 1 && B == 1);
    const int ctx_stride = decode ? c.max_seq : ctx_cols;
    if (decode) {
      blas_attn_scores_batched(m.blas, L.dec_scores, ctx_cols, ctx_stride, D);
      launch_causal_softmax(w.scores, B, H, T, ctx_cols, ctx_stride, pos0,
                            scale, s);
      blas_attn_apply_batched(m.blas, L.dec_apply, ctx_cols, ctx_stride, D);
    } else {
      blas_attn_scores(m.blas, w.q, L.k_cache, w.scores, B, H, Hkv, T, ctx_cols,
                       ctx_stride, c.max_seq, D);
      launch_causal_softmax(w.scores, B, H, T, ctx_cols, ctx_stride, pos0,
                            scale, s);
      blas_attn_apply(m.blas, w.scores, L.v_cache, w.attn, B, H, Hkv, T,
                      ctx_cols, ctx_stride, c.max_seq, D);
    }

    launch_merge_heads(w.attn, w.merged, B, T, H, D, s);
    blas_linear(m.blas, w.merged, L.wo, L.wo_h, w.xh, w.tmp, rows, d, d);
    launch_add_rmsnorm(w.residual, w.tmp, L.ffn_norm, w.h, rows, d, c.eps, s);

    blas_linear(m.blas, w.h, L.w_gate_up, L.w_gate_up_h, w.xh, w.gate_up, rows,
                2 * c.d_ff, d);
    launch_swiglu(w.gate_up, w.ff, rows, c.d_ff, s);
    blas_linear(m.blas, w.ff, L.w_down, L.w_down_h, w.xh, w.tmp, rows, d, c.d_ff);
    const float *next_norm =
        (l + 1 < c.n_layers) ? m.layers[l + 1].attn_norm : m.final_norm;
    launch_add_rmsnorm(w.residual, w.tmp, next_norm, w.h, rows, d, c.eps, s);
  }

  // LM head on the last position of each sequence only: [B, vocab] instead of
  // [B*T, vocab].  The weight is the (tied) embedding table.
  for (int b = 0; b < B; ++b)
    blas_linear(m.blas, w.h + (long)(b * T + T - 1) * d, m.embed, m.embed_h,
                w.xh, w.logits + (long)b * c.vocab, 1, c.vocab, d);
}

// Asynchronous, like every other launcher here: the caller decides where to
// synchronise (../modern's `forward` is the same, which keeps the benchmark
// numbers comparable).
void forward(Model &m, const int *d_ids, int B, int T, int pos0) {
  forward_impl(m, d_ids, B, T, pos_host(pos0), pos0 + T, m.stream);
  m.cache_len = pos0 + T;
}
void model_sync(Model &m) { CUDA_CHECK(cudaStreamSynchronize(m.stream)); }

// ---------------------------------------------------------------------------
// One decode step: sample the token the *previous* pass scored, feed it back
// in, and score the next one.
//
//     sample(logits) -> commit(ids, out[step], step++) -> forward(ids, pos)
//     -> pos++
//
// Every input it needs -- the token id, the position, the step counter --
// lives in device memory, so the step is a pure DAG of kernel launches with no
// host round trip, which is exactly what a CUDA graph can capture and replay.
// ---------------------------------------------------------------------------
static void decode_step(Model &m, int ctx_cols, int top_k, float temperature,
                        unsigned long long seed, cudaStream_t s) {
  const Config &c = m.cfg;
  Workspace &w = m.ws;
  if (top_k <= 1)
    launch_argmax_token(m.sampler, w.logits, c.vocab, w.d_token, s);
  else
    launch_topk_sample(m.sampler, w.logits, c.vocab, top_k, temperature, seed,
                       w.d_step, w.d_token, s);
  launch_commit_token(w.d_token, w.ids, w.d_out, w.d_step, s);
  forward_impl(m, w.ids, 1, 1, pos_dev(w.d_pos), ctx_cols, s);
  launch_advance_pos(w.d_pos, s);
}

// Context bucket: a graph bakes in its launch geometry, so the number of key
// columns must be constant across the replays it serves.  Rounding the context
// up to 128 makes one graph good for 128 consecutive tokens; the softmax masks
// the padding.  Cost: at most 127 columns of wasted GEMM per step, on a GEMM
// whose real cost is the memory traffic of the cache it reads.
static const int kCtxBucket = 128;
static int bucket_for(int ctx, int max_seq) {
  return std::min(((ctx + kCtxBucket - 1) / kCtxBucket) * kCtxBucket, max_seq);
}

static cudaGraphExec_t graph_for(Model &m, int bucket, int top_k,
                                 float temperature, unsigned long long seed) {
  for (auto &g : m.graphs)
    if (g.first == bucket) return g.second;
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  // ThreadLocal capture: cuBLAS may query the handle's stream, and the
  // relaxed mode would let an unrelated library call on another thread be
  // swept into this capture.
  CUDA_CHECK(cudaStreamBeginCapture(m.stream, cudaStreamCaptureModeThreadLocal));
  decode_step(m, bucket, top_k, temperature, seed, m.stream);
  CUDA_CHECK(cudaStreamEndCapture(m.stream, &graph));
  CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
  CUDA_CHECK(cudaGraphDestroy(graph));
  m.graphs.emplace_back(bucket, exec);
  return exec;
}

std::vector<int> generate(Model &m, const std::vector<int> &prompt, int max_new,
                          int top_k, float temperature, unsigned seed) {
  const Config &c = m.cfg;
  std::vector<int> out = prompt;
  // The sampling parameters are baked into the captured graph, so a call with
  // different ones starts from a clean set.
  for (auto &g : m.graphs) cudaGraphExecDestroy(g.second);
  m.graphs.clear();

  // ---- prefill: the whole prompt in one pass, filling the KV cache ----
  CUDA_CHECK(cudaMemcpyAsync(m.ws.ids, prompt.data(), prompt.size() * sizeof(int),
                             cudaMemcpyHostToDevice, m.stream));
  forward_impl(m, m.ws.ids, 1, (int)prompt.size(), pos_host(0),
               (int)prompt.size(), m.stream);
  m.cache_len = (int)prompt.size();

  const int n = std::min(max_new, c.max_seq - m.cache_len);
  if (n <= 0) { CUDA_CHECK(cudaStreamSynchronize(m.stream)); return out; }
  launch_set_counters(m.ws.d_step, m.ws.d_pos, 0, m.cache_len, m.stream);

  // ---- decode: one graph launch per token, no host synchronisation ----
  for (int step = 0; step < n; ++step) {
    const int ctx = m.cache_len + step + 1;
    const int bucket = bucket_for(ctx, c.max_seq);
    if (!m.cfg.use_graph) {
      decode_step(m, bucket, top_k, temperature, seed, m.stream);
      continue;
    }
    bool have = false;
    for (auto &g : m.graphs) have |= (g.first == bucket);
    if (!have) {
      // First step at this bucket runs eagerly.  That is also the warm-up the
      // capture needs: cuBLAS picks (and caches) its kernels on the first call
      // of a shape, and any allocation it does then would abort a capture.
      decode_step(m, bucket, top_k, temperature, seed, m.stream);
      CUDA_CHECK(cudaStreamSynchronize(m.stream));
      graph_for(m, bucket, top_k, temperature, seed);
      continue;
    }
    CUDA_CHECK(cudaGraphLaunch(graph_for(m, bucket, top_k, temperature, seed),
                               m.stream));
  }

  std::vector<int> gen(n);
  CUDA_CHECK(cudaMemcpyAsync(gen.data(), m.ws.d_out, n * sizeof(int),
                             cudaMemcpyDeviceToHost, m.stream));
  CUDA_CHECK(cudaStreamSynchronize(m.stream));
  out.insert(out.end(), gen.begin(), gen.end());
  m.cache_len += n;
  return out;
}
