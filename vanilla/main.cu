// main.cu -- demo driver: builds a randomly-initialised vanilla Transformer,
// runs a forward pass and a greedy decode, and benchmarks the kernels.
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
  printf("\n== GEMM: naive vs shared-memory tiled ==\n");
  Timer t;
  for (int n : {256, 512, 1024, 2048}) {
    size_t sz = (size_t)n * n;
    float *A, *B, *C;
    CUDA_CHECK(cudaMalloc(&A, sz * 4));
    CUDA_CHECK(cudaMalloc(&B, sz * 4));
    CUDA_CHECK(cudaMalloc(&C, sz * 4));
    CUDA_CHECK(cudaMemset(A, 0, sz * 4));
    CUDA_CHECK(cudaMemset(B, 0, sz * 4));
    const int iters = 20;
    launch_gemm_naive(A, B, nullptr, C, n, n, n);
    CUDA_CHECK(cudaDeviceSynchronize());
    t.start();
    for (int i = 0; i < iters; ++i) launch_gemm_naive(A, B, nullptr, C, n, n, n);
    float ms_naive = t.stop() / iters;
    launch_gemm(A, B, nullptr, C, 1, n, n, n, 0, 0, 0, false, 1.f);
    CUDA_CHECK(cudaDeviceSynchronize());
    t.start();
    for (int i = 0; i < iters; ++i)
      launch_gemm(A, B, nullptr, C, 1, n, n, n, 0, 0, 0, false, 1.f);
    float ms_tiled = t.stop() / iters;
    double flop = 2.0 * n * n * n;
    printf("  %5d^3 : naive %8.3f ms (%6.1f GFLOP/s) | tiled %8.3f ms "
           "(%6.1f GFLOP/s) | speedup %.2fx\n",
           n, ms_naive, flop / (ms_naive * 1e6), ms_tiled,
           flop / (ms_tiled * 1e6), ms_naive / ms_tiled);
    cudaFree(A); cudaFree(B); cudaFree(C);
  }
}

static void bench_attention() {
  printf("\n== unfused attention: time and score-matrix footprint ==\n");
  const int B = 1, H = 8, D = 64;
  Timer t;
  for (int T : {128, 256, 512, 1024}) {
    size_t n = (size_t)B * H * T * D;
    size_t ns = (size_t)B * H * T * T;
    float *q, *k, *v, *o, *s;
    CUDA_CHECK(cudaMalloc(&q, n * 4)); CUDA_CHECK(cudaMalloc(&k, n * 4));
    CUDA_CHECK(cudaMalloc(&v, n * 4)); CUDA_CHECK(cudaMalloc(&o, n * 4));
    CUDA_CHECK(cudaMalloc(&s, ns * 4));
    CUDA_CHECK(cudaMemset(q, 0, n * 4)); CUDA_CHECK(cudaMemset(k, 0, n * 4));
    CUDA_CHECK(cudaMemset(v, 0, n * 4));
    multi_head_attention(q, k, v, o, s, B, H, T, T, D, true, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    const int iters = 20;
    t.start();
    for (int i = 0; i < iters; ++i)
      multi_head_attention(q, k, v, o, s, B, H, T, T, D, true, 0);
    float ms = t.stop() / iters;
    printf("  T=%4d : %7.3f ms   scores tensor = %6.2f MB\n", T, ms,
           ns * 4 / (1024.0 * 1024.0));
    cudaFree(q); cudaFree(k); cudaFree(v); cudaFree(o); cudaFree(s);
  }
  printf("  (the score matrix grows as T^2 -- this is what FlashAttention in\n"
         "   ../modern removes entirely)\n");
}

int main(int argc, char **argv) {
  Config cfg;
  cfg.vocab = 1024; cfg.d_model = 256; cfg.n_heads = 4;
  cfg.d_ff = 1024; cfg.n_layers = 2; cfg.max_len = 128; cfg.max_batch = 4;
  for (int i = 1; i < argc - 1; ++i) {
    if (!strcmp(argv[i], "--layers")) cfg.n_layers = atoi(argv[i + 1]);
    if (!strcmp(argv[i], "--d-model")) cfg.d_model = atoi(argv[i + 1]);
    if (!strcmp(argv[i], "--heads")) cfg.n_heads = atoi(argv[i + 1]);
    if (!strcmp(argv[i], "--d-ff")) cfg.d_ff = atoi(argv[i + 1]);
  }

  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  printf("device: %s (sm_%d%d, %d SMs, %.1f GB)\n", prop.name, prop.major,
         prop.minor, prop.multiProcessorCount,
         prop.totalGlobalMem / 1073741824.0);
  printf("config: vocab=%d d_model=%d heads=%d d_ff=%d layers=%d\n", cfg.vocab,
         cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.n_layers);

  Model m;
  model_init_random(m, cfg, 1234u);

  // ---- forward pass over a batch ----
  const int B = 2, T = 32;
  std::vector<int> src(B * T);
  std::mt19937 rng(0);
  for (auto &s : src) s = rng() % cfg.vocab;
  int *d_src;
  CUDA_CHECK(cudaMalloc(&d_src, src.size() * sizeof(int)));
  CUDA_CHECK(cudaMemcpy(d_src, src.data(), src.size() * sizeof(int),
                        cudaMemcpyHostToDevice));

  Timer t;
  encoder_forward(m, d_src, B, T);
  decoder_forward(m, d_src, B, T, T);
  CUDA_CHECK(cudaDeviceSynchronize());
  const int iters = 50;
  t.start();
  for (int i = 0; i < iters; ++i) {
    encoder_forward(m, d_src, B, T);
    decoder_forward(m, d_src, B, T, T);
  }
  float ms = t.stop() / iters;
  printf("\nencoder+decoder forward  B=%d T=%d : %.3f ms (%.0f tok/s)\n", B, T,
         ms, B * T / (ms * 1e-3));

  std::vector<float> logit_head(8);
  CUDA_CHECK(cudaMemcpy(logit_head.data(), m.ws.logits, 8 * sizeof(float),
                        cudaMemcpyDeviceToHost));
  printf("first logits: ");
  for (float x : logit_head) printf("% .4f ", x);
  printf("\n");

  // ---- greedy decode (no KV cache: full recompute every step) ----
  std::vector<int> prompt(src.begin(), src.begin() + T);
  t.start();
  auto out = generate(m, prompt, 16, /*bos=*/1, /*eos=*/2);
  float gen_ms = t.stop();
  printf("\ngreedy decode (%d steps, full recompute): %.2f ms\n",
         (int)out.size() - 1, gen_ms);
  printf("generated ids:");
  for (int id : out) printf(" %d", id);
  printf("\n");

  bench_gemm();
  bench_attention();

  cudaFree(d_src);
  model_free(m);
  return 0;
}
