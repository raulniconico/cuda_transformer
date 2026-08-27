// main.cu -- demo driver and benchmarks for the CUDA-Toolkit Transformer.
//
// Every benchmark here is the same shape as the corresponding one in
// ../modern/main.cu, so the two outputs can be read side by side.
#include "model.h"
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

struct Timer {
  cudaEvent_t a, b;
  Timer() { cudaEventCreate(&a); cudaEventCreate(&b); }
  ~Timer() { cudaEventDestroy(a); cudaEventDestroy(b); }
  void start(cudaStream_t s = 0) { cudaEventRecord(a, s); }
  float stop(cudaStream_t s = 0) {
    cudaEventRecord(b, s);
    cudaEventSynchronize(b);
    float ms;
    cudaEventElapsedTime(&ms, a, b);
    return ms;
  }
};

static void bench_gemm() {
  printf("\n== GEMM: cuBLAS, three arithmetic modes ==\n");
  printf("   reference points on this GPU: ../vanilla tiled 0.93 TFLOP/s,\n"
         "   ../modern register-blocked fp32 9.0 TFLOP/s, wmma fp16 27.2 TFLOP/s\n");
  Timer t;
  Blas b32, btf, b16;
  blas_init(b32, Prec::FP32);
  blas_init(btf, Prec::TF32);
  blas_init(b16, Prec::FP16);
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
    const double flop = 2.0 * n * n * n;
    float ms[3];
    Blas *bs[3] = {&b32, &btf, &b16};
    for (int k = 0; k < 3; ++k) {
      // fp32 and TF32 differ only in the compute type inside blas_linear_f32;
      // the fp16 case is issued directly because both operands are already
      // half here (no per-call cast, which is what the model path does).
      auto call = [&] {
        if (k < 2) { blas_linear_f32(*bs[k], A, B, C, n, n, n); return; }
        const float alpha = 1.f, beta = 0.f;
        CUBLAS_CHECK(cublasGemmEx(bs[k]->h, CUBLAS_OP_T, CUBLAS_OP_N, n, n, n,
                                  &alpha, hb, CUDA_R_16F, n, ha, CUDA_R_16F, n,
                                  &beta, C, CUDA_R_32F, n, CUBLAS_COMPUTE_32F,
                                  CUBLAS_GEMM_DEFAULT));
      };
      call();
      CUDA_CHECK(cudaDeviceSynchronize());
      t.start();
      for (int i = 0; i < iters; ++i) call();
      ms[k] = t.stop() / iters;
    }
    printf("  %5d^3 : fp32 %8.3f ms (%7.0f GFLOP/s) | TF32 %7.3f ms "
           "(%7.0f GFLOP/s) | fp16 %7.3f ms (%7.0f GFLOP/s)\n",
           n, ms[0], flop / (ms[0] * 1e6), ms[1], flop / (ms[1] * 1e6), ms[2],
           flop / (ms[2] * 1e6));
    cudaFree(A); cudaFree(B); cudaFree(C); cudaFree(ha); cudaFree(hb);
  }
  blas_destroy(b32); blas_destroy(btf); blas_destroy(b16);
}

static void bench_attention(Prec prec) {
  printf("\n== attention prefill, cuBLAS batched GEMM + CUB softmax "
         "(B=1, H=8, D=64, causal) ==\n");
  printf("   same shapes as ../modern's FlashAttention benchmark\n");
  const int B = 1, H = 8, D = 64;
  Blas blas;
  blas_init(blas, prec);
  Timer t;
  for (int T : {128, 256, 512, 1024, 2048}) {
    size_t nq = (size_t)B * H * T * D;
    float *q, *k, *v, *o, *s;
    CUDA_CHECK(cudaMalloc(&q, nq * 4)); CUDA_CHECK(cudaMalloc(&k, nq * 4));
    CUDA_CHECK(cudaMalloc(&v, nq * 4)); CUDA_CHECK(cudaMalloc(&o, nq * 4));
    CUDA_CHECK(cudaMalloc(&s, (size_t)B * H * T * T * 4));
    CUDA_CHECK(cudaMemset(q, 0, nq * 4)); CUDA_CHECK(cudaMemset(k, 0, nq * 4));
    CUDA_CHECK(cudaMemset(v, 0, nq * 4));
    auto run = [&] {
      blas_attn_scores(blas, q, k, s, B, H, H, T, T, T, T, D);
      launch_causal_softmax(s, B, H, T, T, T, pos_host(0), 1.f / sqrtf((float)D));
      blas_attn_apply(blas, s, v, o, B, H, H, T, T, T, T, D);
    };
    run();
    CUDA_CHECK(cudaDeviceSynchronize());
    const int iters = 20;
    t.start();
    for (int i = 0; i < iters; ++i) run();
    float ms = t.stop() / iters;
    printf("  T=%4d : %7.3f ms   score matrix = %.2f MB (materialised; "
           "FlashAttention needs 0)\n",
           T, ms, (double)B * H * T * T * 4 / (1024.0 * 1024.0));
    cudaFree(q); cudaFree(k); cudaFree(v); cudaFree(o); cudaFree(s);
  }
  blas_destroy(blas);
}

static void bench_decode(Model &m) {
  printf("\n== decoding: KV cache, CUDA graph, full recompute ==\n");
  Config &c = m.cfg;
  Timer t;
  const int iters = 50;
  std::vector<int> ids(256, 5);
  int *d_ids;
  CUDA_CHECK(cudaMalloc(&d_ids, ids.size() * sizeof(int)));
  CUDA_CHECK(cudaMemcpy(d_ids, ids.data(), ids.size() * sizeof(int),
                        cudaMemcpyHostToDevice));
  for (int ctx : {128, 256}) {
    std::vector<int> prompt(ctx, 5);
    // (a) forward only, one launch per kernel -- directly comparable to
    //     ../modern's "cached step" number, which measures the same thing.
    forward(m, d_ids, 1, ctx, 0);
    forward(m, d_ids, 1, 1, ctx);
    model_sync(m);
    t.start(0);
    for (int i = 0; i < iters; ++i) forward(m, d_ids, 1, 1, ctx);
    float ms_fwd = t.stop(0) / iters;

    // (b) the whole decode step -- forward + on-device sampling + feedback --
    //     eagerly, and (c) the same step replayed from a CUDA graph.
    c.use_graph = false;
    generate(m, prompt, 4, 1, 1.f, 1);
    model_sync(m);
    t.start(0);
    generate(m, prompt, iters, 1, 1.f, 1);
    float ms_step = t.stop(0) / iters;

    c.use_graph = true;
    generate(m, prompt, 4, 1, 1.f, 1);         // warm-up + capture
    model_sync(m);
    t.start(0);
    generate(m, prompt, iters, 1, 1.f, 1);
    float ms_graph = t.stop(0) / iters;

    // (d) what a cache-less design pays: rerun the whole prefix every token.
    t.start(0);
    for (int i = 0; i < iters; ++i) forward(m, d_ids, 1, ctx, 0);
    float ms_full = t.stop(0) / iters;

    printf("  ctx=%4d : forward only %6.3f ms | full step eager %6.3f ms | "
           "full step in a graph %6.3f ms (%.0f tok/s) | recompute %6.3f ms\n",
           ctx, ms_fwd, ms_step, ms_graph, 1000.f / ms_graph, ms_full);
  }
  printf("  the graph and the eager step are close here because the step is\n"
         "  GPU-bound at this size; where launches dominate the graph wins --\n"
         "  `--layers 1 --d-model 128 --heads 4 --kv-heads 1` gives 0.032 ms\n"
         "  against 0.045 ms for the same step.\n");
  cudaFree(d_ids);
  const int D = c.head_dim();
  double cache_mb = (double)c.n_layers * 2 * c.max_batch * c.n_kv_heads *
                    c.max_seq * D * 4 / (1024.0 * 1024.0);
  printf("  KV cache: %.2f MB with GQA (%d KV heads) vs %.2f MB with full MHA "
         "-- %.1fx smaller\n",
         cache_mb, c.n_kv_heads, cache_mb * c.n_heads / c.n_kv_heads,
         (double)c.n_heads / c.n_kv_heads);
}

int main(int argc, char **argv) {
  Config cfg;
  bool do_bench = true;
  for (int i = 1; i < argc; ++i) {
    if (!strcmp(argv[i], "--tc")) cfg.prec = Prec::FP16;
    else if (!strcmp(argv[i], "--tf32")) cfg.prec = Prec::TF32;
    else if (!strcmp(argv[i], "--no-graph")) cfg.use_graph = false;
    else if (!strcmp(argv[i], "--no-bench")) do_bench = false;
    else if (!strcmp(argv[i], "--layers") && i + 1 < argc) cfg.n_layers = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--d-model") && i + 1 < argc) cfg.d_model = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--heads") && i + 1 < argc) cfg.n_heads = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--kv-heads") && i + 1 < argc) cfg.n_kv_heads = atoi(argv[++i]);
  }

  // Queried through cudaDeviceGetAttribute rather than cudaGetDeviceProperties:
  // the latter is a versioned symbol (cudaGetDeviceProperties_v2) that differs
  // between the toolkit that compiles this and the one that ships the cuBLAS
  // being linked.  The attribute API has no such split.
  int major = 0, minor = 0, sms = 0, rt = 0, ver = 0;
  size_t mem_free = 0, mem_total = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0));
  CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0));
  CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
  CUDA_CHECK(cudaMemGetInfo(&mem_free, &mem_total));
  cudaRuntimeGetVersion(&rt);
  printf("device: sm_%d%d, %d SMs, %.1f GB, CUDA runtime %d.%d\n", major, minor,
         sms, mem_total / 1073741824.0, rt / 1000, (rt % 1000) / 10);
  {
    cublasHandle_t h; cublasCreate(&h); cublasGetVersion(h, &ver); cublasDestroy(h);
    printf("cuBLAS %d.%d.%d\n", ver / 10000, (ver / 100) % 100, ver % 100);
  }
  printf("config: vocab=%d d_model=%d heads=%d kv_heads=%d d_ff=%d layers=%d "
         "max_seq=%d  [%s]%s\n",
         cfg.vocab, cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ff,
         cfg.n_layers, cfg.max_seq, prec_name(cfg.prec),
         cfg.use_graph ? " [CUDA graph decode]" : "");

  Model m;
  model_init_random(m, cfg, 1234u);

  const int T = 256;
  std::vector<int> prompt(T);
  std::mt19937 rng(0);
  for (auto &s : prompt) s = rng() % cfg.vocab;
  int *d_ids;
  CUDA_CHECK(cudaMalloc(&d_ids, T * sizeof(int)));
  CUDA_CHECK(cudaMemcpy(d_ids, prompt.data(), T * sizeof(int), cudaMemcpyHostToDevice));
  Timer t;
  forward(m, d_ids, 1, T, 0);
  model_sync(m);
  t.start();
  for (int i = 0; i < 20; ++i) forward(m, d_ids, 1, T, 0);
  float ms_prefill = t.stop() / 20;
  printf("\nprefill %d tokens : %.3f ms (%.0f tok/s)\n", T, ms_prefill,
         T / (ms_prefill * 1e-3));

  std::vector<int> short_prompt(prompt.begin(), prompt.begin() + 32);
  generate(m, short_prompt, 32, 1, 1.0f, 42);      // warm-up + capture
  t.start();
  auto greedy = generate(m, short_prompt, 32, /*top_k=*/1, 1.0f, 42);
  float ms_greedy = t.stop();
  printf("greedy decode  : 32 tokens in %.2f ms (%.3f ms/token)\n", ms_greedy,
         ms_greedy / 32);
  printf("  ids:");
  for (size_t i = short_prompt.size(); i < greedy.size(); ++i) printf(" %d", greedy[i]);
  printf("\n");

  auto sampled = generate(m, short_prompt, 32, /*top_k=*/40, 0.8f, 7);
  printf("top-k=40 T=0.8 :");
  for (size_t i = short_prompt.size(); i < sampled.size(); ++i) printf(" %d", sampled[i]);
  printf("\n  (random weights, so the ids are meaningless -- but greedy is\n"
         "   deterministic while top-k sampling explores, which is the point;\n"
         "   both are drawn entirely on the device)\n");

  if (do_bench) {
    bench_gemm();
    bench_attention(cfg.prec);
    bench_decode(m);
  }
  cudaFree(d_ids);
  model_free(m);
  return 0;
}
