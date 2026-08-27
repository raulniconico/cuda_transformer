// main.cu -- demo driver and benchmarks for the modern CUDA Transformer.
#include "model.h"
#include <cstdio>
#include <cstring>
#include <random>

struct Timer {
  cudaEvent_t a, b;
  Timer() { cudaEventCreate(&a); cudaEventCreate(&b); }
  ~Timer() { cudaEventDestroy(a); cudaEventDestroy(b); }
  void start() { cudaEventRecord(a); }
  float stop() {
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    float ms;
    cudaEventElapsedTime(&ms, a, b);
    return ms;
  }
};

static void bench_gemm() {
  printf("\n== GEMM: fp32 register-blocked vs fp16 tensor cores ==\n");
  printf("   (../vanilla's shared-memory-tiled kernel reaches ~0.93 TFLOP/s here)\n");
  Timer t;
  for (int n : {512, 1024, 2048, 4096}) {
    size_t sz = (size_t)n * n;
    float *A, *B, *C;
    CUDA_CHECK(cudaMalloc(&A, sz * 4)); CUDA_CHECK(cudaMalloc(&B, sz * 4));
    CUDA_CHECK(cudaMalloc(&C, sz * 4));
    CUDA_CHECK(cudaMemset(A, 1, sz * 4)); CUDA_CHECK(cudaMemset(B, 1, sz * 4));
    __half *ha, *hb;
    CUDA_CHECK(cudaMalloc(&ha, sz * 2)); CUDA_CHECK(cudaMalloc(&hb, sz * 2));
    launch_cast_to_half(A, ha, (int)sz);
    launch_cast_to_half(B, hb, (int)sz);
    const int iters = 10;
    double flop = 2.0 * n * n * n;

    launch_sgemm(A, B, nullptr, C, n, n, n, true, 1.f);
    CUDA_CHECK(cudaDeviceSynchronize());
    t.start();
    for (int i = 0; i < iters; ++i) launch_sgemm(A, B, nullptr, C, n, n, n, true, 1.f);
    float ms32 = t.stop() / iters;

    launch_hgemm_tc(ha, hb, nullptr, C, n, n, n);
    CUDA_CHECK(cudaDeviceSynchronize());
    t.start();
    for (int i = 0; i < iters; ++i) launch_hgemm_tc(ha, hb, nullptr, C, n, n, n);
    float ms16 = t.stop() / iters;

    printf("  %5d^3 : fp32 %8.3f ms (%7.0f GFLOP/s) | fp16 TC %7.3f ms "
           "(%7.0f GFLOP/s) | %.2fx\n",
           n, ms32, flop / (ms32 * 1e6), ms16, flop / (ms16 * 1e6), ms32 / ms16);
    cudaFree(A); cudaFree(B); cudaFree(C); cudaFree(ha); cudaFree(hb);
  }
}

static void bench_attention() {
  printf("\n== FlashAttention prefill (B=1, H=8, D=64, causal) ==\n");
  printf("   same shapes as ../vanilla's unfused attention benchmark\n");
  const int B = 1, H = 8, D = 64;
  Timer t;
  for (int T : {128, 256, 512, 1024, 2048}) {
    size_t nq = (size_t)B * H * T * D, nkv = (size_t)B * H * T * D;
    float *q, *k, *v, *o;
    CUDA_CHECK(cudaMalloc(&q, nq * 4)); CUDA_CHECK(cudaMalloc(&k, nkv * 4));
    CUDA_CHECK(cudaMalloc(&v, nkv * 4)); CUDA_CHECK(cudaMalloc(&o, nq * 4));
    CUDA_CHECK(cudaMemset(q, 0, nq * 4)); CUDA_CHECK(cudaMemset(k, 0, nkv * 4));
    CUDA_CHECK(cudaMemset(v, 0, nkv * 4));
    launch_flash_prefill(q, k, v, o, B, H, H, T, T, D, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    const int iters = 20;
    t.start();
    for (int i = 0; i < iters; ++i)
      launch_flash_prefill(q, k, v, o, B, H, H, T, T, D, 0);
    float ms = t.stop() / iters;
    printf("  T=%4d : %7.3f ms   attention scratch = 0 MB (never materialised;"
           " vanilla needs %.2f MB)\n",
           T, ms, (double)B * H * T * T * 4 / (1024.0 * 1024.0));
    cudaFree(q); cudaFree(k); cudaFree(v); cudaFree(o);
  }
}

static void bench_decode(Model &m) {
  printf("\n== decoding: KV cache vs full recompute ==\n");
  const Config &c = m.cfg;
  Timer t;
  std::vector<int> ids(256, 5);
  int *d_ids;
  CUDA_CHECK(cudaMalloc(&d_ids, ids.size() * sizeof(int)));
  CUDA_CHECK(cudaMemcpy(d_ids, ids.data(), ids.size() * sizeof(int),
                        cudaMemcpyHostToDevice));
  for (int ctx : {128, 256}) {
    // cached: one token attending to `ctx` cached keys
    forward(m, d_ids, 1, ctx, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    const int iters = 50;
    t.start();
    for (int i = 0; i < iters; ++i) forward(m, d_ids, 1, 1, ctx);
    float ms_cached = t.stop() / iters;
    // uncached: what the vanilla design does -- rerun the whole prefix
    t.start();
    for (int i = 0; i < iters; ++i) forward(m, d_ids, 1, ctx, 0);
    float ms_full = t.stop() / iters;
    printf("  ctx=%4d : cached step %6.3f ms (%6.0f tok/s) | full recompute "
           "%7.3f ms | %.1fx\n",
           ctx, ms_cached, 1000.f / ms_cached, ms_full, ms_full / ms_cached);
  }
  cudaFree(d_ids);
  const int D = c.head_dim();
  double cache_mb = (double)c.n_layers * 2 * c.max_batch * c.n_kv_heads *
                    c.max_seq * D * 4 / (1024.0 * 1024.0);
  double mha_mb = cache_mb * (double)c.n_heads / c.n_kv_heads;
  printf("  KV cache: %.2f MB with GQA (%d KV heads) vs %.2f MB with full MHA "
         "(%d heads) -- %.1fx smaller\n",
         cache_mb, c.n_kv_heads, mha_mb, c.n_heads,
         (double)c.n_heads / c.n_kv_heads);
}

int main(int argc, char **argv) {
  Config cfg;
  bool do_bench = true;
  for (int i = 1; i < argc; ++i) {
    if (!strcmp(argv[i], "--tc")) cfg.use_tc = true;
    else if (!strcmp(argv[i], "--no-bench")) do_bench = false;
    else if (!strcmp(argv[i], "--layers") && i + 1 < argc) cfg.n_layers = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--d-model") && i + 1 < argc) cfg.d_model = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--heads") && i + 1 < argc) cfg.n_heads = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--kv-heads") && i + 1 < argc) cfg.n_kv_heads = atoi(argv[++i]);
  }

  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  printf("device: %s (sm_%d%d, %d SMs, %.1f GB)\n", prop.name, prop.major,
         prop.minor, prop.multiProcessorCount, prop.totalGlobalMem / 1073741824.0);
  printf("config: vocab=%d d_model=%d heads=%d kv_heads=%d d_ff=%d layers=%d "
         "max_seq=%d %s\n",
         cfg.vocab, cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ff,
         cfg.n_layers, cfg.max_seq, cfg.use_tc ? "[fp16 tensor cores]" : "[fp32]");

  Model m;
  model_init_random(m, cfg, 1234u);

  // ---- prefill throughput ----
  const int T = 256;
  std::vector<int> prompt(T);
  std::mt19937 rng(0);
  for (auto &s : prompt) s = rng() % cfg.vocab;
  int *d_ids;
  CUDA_CHECK(cudaMalloc(&d_ids, T * sizeof(int)));
  CUDA_CHECK(cudaMemcpy(d_ids, prompt.data(), T * sizeof(int), cudaMemcpyHostToDevice));
  Timer t;
  forward(m, d_ids, 1, T, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  t.start();
  for (int i = 0; i < 20; ++i) forward(m, d_ids, 1, T, 0);
  float ms_prefill = t.stop() / 20;
  printf("\nprefill %d tokens : %.3f ms (%.0f tok/s)\n", T, ms_prefill,
         T / (ms_prefill * 1e-3));

  // ---- generation ----
  std::vector<int> short_prompt(prompt.begin(), prompt.begin() + 32);
  t.start();
  auto greedy = generate(m, short_prompt, 32, /*top_k=*/1, 1.0f, 42);
  float ms_greedy = t.stop();
  printf("greedy decode  : 32 tokens in %.2f ms (%.1f ms/token)\n", ms_greedy,
         ms_greedy / 32);
  printf("  ids:");
  for (size_t i = short_prompt.size(); i < greedy.size(); ++i) printf(" %d", greedy[i]);
  printf("\n");

  auto sampled = generate(m, short_prompt, 32, /*top_k=*/40, 0.8f, 7);
  printf("top-k=40 T=0.8 :");
  for (size_t i = short_prompt.size(); i < sampled.size(); ++i) printf(" %d", sampled[i]);
  printf("\n  (random weights, so the ids are meaningless -- but greedy is\n"
         "   deterministic while top-k sampling explores, which is the point)\n");

  if (do_bench) {
    bench_gemm();
    bench_attention();
    bench_decode(m);
  }
  cudaFree(d_ids);
  model_free(m);
  return 0;
}
