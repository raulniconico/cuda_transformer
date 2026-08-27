// test_kernels.cu -- every kernel checked against a straightforward CPU
// reference implementation.  Run with `./test_kernels`.
#include "kernels.cuh"
#include <random>
#include <vector>
#include <cstdio>

static int g_fail = 0;

static void report(const char *name, const std::vector<float> &got,
                   const std::vector<float> &ref, float tol = 2e-4f) {
  double worst = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    double d = fabs((double)got[i] - (double)ref[i]);
    double denom = 1.0 + fabs((double)ref[i]);
    worst = fmax(worst, d / denom);
  }
  bool ok = worst <= tol;
  if (!ok) ++g_fail;
  printf("  %-28s max rel err = %.3e   %s\n", name, worst, ok ? "PASS" : "FAIL");
}

static std::vector<float> randvec(size_t n, std::mt19937 &rng, float s = 1.f) {
  std::normal_distribution<float> nd(0.f, s);
  std::vector<float> v(n);
  for (auto &x : v) x = nd(rng);
  return v;
}
static float *up(const std::vector<float> &h) {
  float *d;
  CUDA_CHECK(cudaMalloc(&d, h.size() * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(d, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice));
  return d;
}
static std::vector<float> down(const float *d, size_t n) {
  std::vector<float> h(n);
  CUDA_CHECK(cudaMemcpy(h.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost));
  return h;
}

// ---------------------------- CPU references -------------------------------
static void cpu_gemm(const float *A, const float *B, const float *bias,
                     float *C, int M, int N, int K, bool trans_b, float alpha) {
  for (int m = 0; m < M; ++m)
    for (int n = 0; n < N; ++n) {
      double acc = 0;
      for (int k = 0; k < K; ++k)
        acc += (double)A[m * K + k] * (trans_b ? B[n * K + k] : B[k * N + n]);
      C[m * N + n] = (float)(acc * alpha) + (bias ? bias[n] : 0.f);
    }
}
static void cpu_softmax_row(float *r, int n) {
  float mx = -INFINITY;
  for (int i = 0; i < n; ++i) mx = fmaxf(mx, r[i]);
  float s = 0;
  for (int i = 0; i < n; ++i) { r[i] = expf(r[i] - mx); s += r[i]; }
  for (int i = 0; i < n; ++i) r[i] /= s;
}

int main() {
  std::mt19937 rng(7);
  printf("vanilla CUDA transformer -- kernel unit tests\n");

  // ---- GEMM (tiled, trans_b, bias, alpha) and the naive baseline ----------
  {
    int M = 67, N = 130, K = 71;
    auto A = randvec((size_t)M * K, rng), B = randvec((size_t)N * K, rng),
         bias = randvec(N, rng);
    std::vector<float> ref((size_t)M * N);
    cpu_gemm(A.data(), B.data(), bias.data(), ref.data(), M, N, K, true, 0.7f);
    float *dA = up(A), *dB = up(B), *db = up(bias), *dC;
    CUDA_CHECK(cudaMalloc(&dC, (size_t)M * N * sizeof(float)));
    launch_gemm(dA, dB, db, dC, 1, M, N, K, 0, 0, 0, true, 0.7f);
    report("gemm tiled (B^T, bias, a)", down(dC, (size_t)M * N), ref);

    std::vector<float> refn((size_t)M * N);
    auto B2 = randvec((size_t)K * N, rng);
    cpu_gemm(A.data(), B2.data(), nullptr, refn.data(), M, N, K, false, 1.f);
    float *dB2 = up(B2);
    launch_gemm_naive(dA, dB2, nullptr, dC, M, N, K);
    report("gemm naive", down(dC, (size_t)M * N), refn);
    launch_gemm(dA, dB2, nullptr, dC, 1, M, N, K, 0, 0, 0, false, 1.f);
    report("gemm tiled (B, no bias)", down(dC, (size_t)M * N), refn);
    cudaFree(dA); cudaFree(dB); cudaFree(db); cudaFree(dC); cudaFree(dB2);
  }

  // ---- batched GEMM with strides -----------------------------------------
  {
    int Bn = 5, M = 33, N = 40, K = 17;
    auto A = randvec((size_t)Bn * M * K, rng), Bm = randvec((size_t)Bn * K * N, rng);
    std::vector<float> ref((size_t)Bn * M * N);
    for (int b = 0; b < Bn; ++b)
      cpu_gemm(A.data() + (size_t)b * M * K, Bm.data() + (size_t)b * K * N,
               nullptr, ref.data() + (size_t)b * M * N, M, N, K, false, 1.f);
    float *dA = up(A), *dB = up(Bm), *dC;
    CUDA_CHECK(cudaMalloc(&dC, (size_t)Bn * M * N * sizeof(float)));
    launch_gemm(dA, dB, nullptr, dC, Bn, M, N, K, (long)M * K, (long)K * N,
                (long)M * N, false, 1.f);
    report("gemm batched (strided)", down(dC, (size_t)Bn * M * N), ref);
    cudaFree(dA); cudaFree(dB); cudaFree(dC);
  }

  // ---- LayerNorm ----------------------------------------------------------
  {
    int rows = 23, cols = 257;
    auto x = randvec((size_t)rows * cols, rng, 3.f);
    auto g = randvec(cols, rng), b = randvec(cols, rng);
    std::vector<float> ref((size_t)rows * cols);
    for (int r = 0; r < rows; ++r) {
      double mu = 0;
      for (int j = 0; j < cols; ++j) mu += x[r * cols + j];
      mu /= cols;
      double var = 0;
      for (int j = 0; j < cols; ++j) { double d = x[r * cols + j] - mu; var += d * d; }
      var /= cols;
      for (int j = 0; j < cols; ++j)
        ref[r * cols + j] = (float)((x[r * cols + j] - mu) / sqrt(var + 1e-5)) * g[j] + b[j];
    }
    float *dx = up(x), *dg = up(g), *db = up(b), *dy;
    CUDA_CHECK(cudaMalloc(&dy, x.size() * sizeof(float)));
    launch_layernorm(dx, dg, db, dy, rows, cols, 1e-5f);
    report("layernorm", down(dy, x.size()), ref);
    cudaFree(dx); cudaFree(dg); cudaFree(db); cudaFree(dy);
  }

  // ---- activations --------------------------------------------------------
  {
    int n = 4097;
    auto x = randvec(n, rng, 2.f);
    std::vector<float> r_relu(n), r_gelu(n);
    for (int i = 0; i < n; ++i) {
      r_relu[i] = fmaxf(0.f, x[i]);
      float v = x[i];
      r_gelu[i] = 0.5f * v * (1.f + tanhf(0.7978845608f * (v + 0.044715f * v * v * v)));
    }
    float *d = up(x);
    launch_relu(d, n);
    report("relu", down(d, n), r_relu);
    CUDA_CHECK(cudaMemcpy(d, x.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    launch_gelu(d, n);
    report("gelu", down(d, n), r_gelu);
    cudaFree(d);
  }

  // ---- causal masked softmax ---------------------------------------------
  {
    int bh = 3, T = 65;
    auto x = randvec((size_t)bh * T * T, rng, 2.f);
    std::vector<float> ref = x;
    for (int b = 0; b < bh; ++b)
      for (int i = 0; i < T; ++i) {
        float *r = ref.data() + ((size_t)b * T + i) * T;
        for (int j = i + 1; j < T; ++j) r[j] = -INFINITY;
        cpu_softmax_row(r, T);
      }
    float *d = up(x);
    launch_masked_softmax(d, bh, T, T, true, 0);
    report("softmax (causal mask)", down(d, x.size()), ref);
    cudaFree(d);
  }

  // ---- split / merge heads -----------------------------------------------
  {
    int B = 3, T = 9, H = 4, D = 16;
    auto x = randvec((size_t)B * T * H * D, rng);
    std::vector<float> ref((size_t)B * H * T * D);
    for (int b = 0; b < B; ++b)
      for (int t = 0; t < T; ++t)
        for (int h = 0; h < H; ++h)
          for (int d = 0; d < D; ++d)
            ref[((b * H + h) * T + t) * D + d] = x[(b * T + t) * H * D + h * D + d];
    float *dx = up(x), *dy, *dz;
    CUDA_CHECK(cudaMalloc(&dy, x.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dz, x.size() * sizeof(float)));
    launch_split_heads(dx, dy, B, T, H, D);
    report("split_heads", down(dy, x.size()), ref);
    launch_merge_heads(dy, dz, B, T, H, D);
    report("merge_heads (roundtrip)", down(dz, x.size()), x);
    cudaFree(dx); cudaFree(dy); cudaFree(dz);
  }

  // ---- full multi-head attention -----------------------------------------
  {
    int B = 2, H = 3, T = 33, D = 32;
    size_t n = (size_t)B * H * T * D;
    auto q = randvec(n, rng), k = randvec(n, rng), v = randvec(n, rng);
    std::vector<float> ref(n, 0.f), row(T);
    float scale = 1.f / sqrtf((float)D);
    for (int bh = 0; bh < B * H; ++bh) {
      const float *Q = q.data() + (size_t)bh * T * D;
      const float *K = k.data() + (size_t)bh * T * D;
      const float *V = v.data() + (size_t)bh * T * D;
      float *O = ref.data() + (size_t)bh * T * D;
      for (int i = 0; i < T; ++i) {
        for (int j = 0; j < T; ++j) {
          double s = 0;
          for (int d = 0; d < D; ++d) s += (double)Q[i * D + d] * K[j * D + d];
          row[j] = (j <= i) ? (float)(s * scale) : -INFINITY;
        }
        cpu_softmax_row(row.data(), T);
        for (int d = 0; d < D; ++d) {
          double acc = 0;
          for (int j = 0; j < T; ++j) acc += (double)row[j] * V[j * D + d];
          O[i * D + d] = (float)acc;
        }
      }
    }
    float *dq = up(q), *dk = up(k), *dv = up(v), *dout, *dsc;
    CUDA_CHECK(cudaMalloc(&dout, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dsc, (size_t)B * H * T * T * sizeof(float)));
    multi_head_attention(dq, dk, dv, dout, dsc, B, H, T, T, D, true, 0);
    report("multi_head_attention", down(dout, n), ref);
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dout); cudaFree(dsc);
  }

  // ---- embedding + sinusoidal PE -----------------------------------------
  {
    int V = 100, d = 64, T = 7;
    auto table = randvec((size_t)V * d, rng);
    std::vector<int> ids(T);
    for (int i = 0; i < T; ++i) ids[i] = (i * 13 + 5) % V;
    float scale = sqrtf((float)d);
    std::vector<float> ref((size_t)T * d);
    for (int t = 0; t < T; ++t)
      for (int j = 0; j < d; ++j) {
        float pe = powf(10000.f, -(2.f * (j / 2)) / d) * t;
        ref[t * d + j] = table[(size_t)ids[t] * d + j] * scale +
                         ((j & 1) ? cosf(pe) : sinf(pe));
      }
    float *dt = up(table), *dy;
    int *di;
    CUDA_CHECK(cudaMalloc(&di, T * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(di, ids.data(), T * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&dy, (size_t)T * d * sizeof(float)));
    launch_embedding(di, dt, dy, T, d, scale);
    launch_add_sinusoidal_pe(dy, 1, T, d, 0);
    report("embedding + sinusoidal PE", down(dy, (size_t)T * d), ref, 1e-3f);
    cudaFree(dt); cudaFree(dy); cudaFree(di);
  }

  // ---- argmax -------------------------------------------------------------
  {
    int rows = 5, cols = 1001;
    auto x = randvec((size_t)rows * cols, rng);
    std::vector<float> ref(rows);
    for (int r = 0; r < rows; ++r) {
      int best = 0;
      for (int j = 1; j < cols; ++j)
        if (x[r * cols + j] > x[r * cols + best]) best = j;
      ref[r] = (float)best;
    }
    float *dx = up(x);
    int *di;
    CUDA_CHECK(cudaMalloc(&di, rows * sizeof(int)));
    launch_argmax_rows(dx, di, rows, cols);
    std::vector<int> hi(rows);
    CUDA_CHECK(cudaMemcpy(hi.data(), di, rows * sizeof(int), cudaMemcpyDeviceToHost));
    std::vector<float> got(rows);
    for (int r = 0; r < rows; ++r) got[r] = (float)hi[r];
    report("argmax_rows", got, ref, 0.f);
    cudaFree(dx); cudaFree(di);
  }

  printf(g_fail ? "\n%d test(s) FAILED\n" : "\nall tests passed\n", g_fail);
  return g_fail ? 1 : 0;
}
