// test_kernels.cu -- CPU-reference tests for every modern kernel.
#include "kernels.cuh"
#include <random>
#include <vector>
#include <cstdio>
#include <algorithm>

static int g_fail = 0;
static void report(const char *name, const std::vector<float> &got,
                   const std::vector<float> &ref, float tol = 2e-4f) {
  double worst = 0.0;
  for (size_t i = 0; i < ref.size(); ++i)
    worst = fmax(worst, fabs((double)got[i] - (double)ref[i]) /
                            (1.0 + fabs((double)ref[i])));
  bool ok = worst <= tol;
  if (!ok) ++g_fail;
  printf("  %-32s max rel err = %.3e   %s\n", name, worst, ok ? "PASS" : "FAIL");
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
static float silu_h(float x) { return x / (1.f + expf(-x)); }

int main() {
  std::mt19937 rng(11);
  printf("modern CUDA transformer -- kernel unit tests\n");

  // ---- register-blocked SGEMM, ragged shape, B^T + bias + alpha ----
  {
    int M = 67, N = 130, K = 71;
    auto A = randvec((size_t)M * K, rng), B = randvec((size_t)N * K, rng),
         bias = randvec(N, rng);
    std::vector<float> ref((size_t)M * N);
    for (int m = 0; m < M; ++m)
      for (int n = 0; n < N; ++n) {
        double s = 0;
        for (int k = 0; k < K; ++k) s += (double)A[m * K + k] * B[n * K + k];
        ref[m * N + n] = (float)(s * 0.5) + bias[n];
      }
    float *dA = up(A), *dB = up(B), *db = up(bias), *dC;
    CUDA_CHECK(cudaMalloc(&dC, (size_t)M * N * 4));
    launch_sgemm(dA, dB, db, dC, M, N, K, true, 0.5f);
    report("sgemm register-tiled (ragged)", down(dC, (size_t)M * N), ref);
    // aligned shape exercises the float4 fast path
    cudaFree(dA); cudaFree(dB); cudaFree(db); cudaFree(dC);
  }
  {
    int M = 256, N = 256, K = 128;
    auto A = randvec((size_t)M * K, rng), B = randvec((size_t)N * K, rng);
    std::vector<float> ref((size_t)M * N);
    for (int m = 0; m < M; ++m)
      for (int n = 0; n < N; ++n) {
        double s = 0;
        for (int k = 0; k < K; ++k) s += (double)A[m * K + k] * B[n * K + k];
        ref[m * N + n] = (float)s;
      }
    float *dA = up(A), *dB = up(B), *dC;
    CUDA_CHECK(cudaMalloc(&dC, (size_t)M * N * 4));
    launch_sgemm(dA, dB, nullptr, dC, M, N, K, true, 1.f);
    report("sgemm (aligned float4 path)", down(dC, (size_t)M * N), ref);
    launch_gemv(dA, dB, nullptr, dC, 4, N, K);
    std::vector<float> ref4(ref.begin(), ref.begin() + 4 * N);
    report("gemv (decode path)", down(dC, (size_t)4 * N), ref4);

    __half *ha, *hb;
    CUDA_CHECK(cudaMalloc(&ha, (size_t)M * K * 2));
    CUDA_CHECK(cudaMalloc(&hb, (size_t)N * K * 2));
    launch_cast_to_half(dA, ha, M * K);
    launch_cast_to_half(dB, hb, N * K);
    // Reference for the tensor-core path must use fp16-rounded *inputs*: the
    // kernel accumulates in fp32, so the only error it may show is the fp16
    // representation error of A and B (~1e-3 relative), not drift with K.
    std::vector<float> ref_h((size_t)M * N);
    for (int m = 0; m < M; ++m)
      for (int n = 0; n < N; ++n) {
        double s = 0;
        for (int k = 0; k < K; ++k)
          s += (double)__half2float(__float2half(A[m * K + k])) *
               (double)__half2float(__float2half(B[n * K + k]));
        ref_h[m * N + n] = (float)s;
      }
    launch_hgemm_tc(ha, hb, nullptr, dC, M, N, K);
    report("hgemm tensor cores (vs fp16 ref)", down(dC, (size_t)M * N), ref_h, 1e-5f);
    {   // and report the gap against the fp32 reference, which is the real
        // precision cost of running this GEMM on tensor cores
      auto got = down(dC, (size_t)M * N);
      double worst = 0;
      for (size_t i = 0; i < ref.size(); ++i)
        worst = fmax(worst, fabs(got[i] - ref[i]) / (1.0 + fabs(ref[i])));
      printf("  %-32s max rel err = %.3e   (fp16 input rounding)\n",
             "  ^ same kernel vs fp32 ref", worst);
    }
    cudaFree(dA); cudaFree(dB); cudaFree(dC); cudaFree(ha); cudaFree(hb);
  }

  // ---- RMSNorm and fused add+RMSNorm ----
  {
    int rows = 17, cols = 512;
    auto x = randvec((size_t)rows * cols, rng, 2.f), g = randvec(cols, rng);
    std::vector<float> ref((size_t)rows * cols);
    for (int r = 0; r < rows; ++r) {
      double ss = 0;
      for (int j = 0; j < cols; ++j) ss += (double)x[r * cols + j] * x[r * cols + j];
      double inv = 1.0 / sqrt(ss / cols + 1e-5);
      for (int j = 0; j < cols; ++j) ref[r * cols + j] = (float)(x[r * cols + j] * inv) * g[j];
    }
    float *dx = up(x), *dg = up(g), *dy;
    CUDA_CHECK(cudaMalloc(&dy, x.size() * 4));
    launch_rmsnorm(dx, dg, dy, rows, cols, 1e-5f);
    report("rmsnorm", down(dy, x.size()), ref);

    auto res = randvec((size_t)rows * cols, rng);
    std::vector<float> ref_res(res.size()), ref_y(res.size());
    for (int r = 0; r < rows; ++r) {
      double ss = 0;
      for (int j = 0; j < cols; ++j) {
        ref_res[r * cols + j] = res[r * cols + j] + x[r * cols + j];
        ss += (double)ref_res[r * cols + j] * ref_res[r * cols + j];
      }
      double inv = 1.0 / sqrt(ss / cols + 1e-5);
      for (int j = 0; j < cols; ++j)
        ref_y[r * cols + j] = (float)(ref_res[r * cols + j] * inv) * g[j];
    }
    float *dres = up(res);
    launch_add_rmsnorm(dres, dx, dg, dy, rows, cols, 1e-5f);
    report("add_rmsnorm (residual out)", down(dres, res.size()), ref_res);
    report("add_rmsnorm (normed out)", down(dy, res.size()), ref_y);
    cudaFree(dx); cudaFree(dg); cudaFree(dy); cudaFree(dres);
  }

  // ---- SwiGLU ----
  {
    int rows = 9, d_ff = 300;
    auto in = randvec((size_t)rows * 2 * d_ff, rng);
    std::vector<float> ref((size_t)rows * d_ff);
    for (int r = 0; r < rows; ++r)
      for (int j = 0; j < d_ff; ++j)
        ref[r * d_ff + j] = silu_h(in[r * 2 * d_ff + j]) * in[r * 2 * d_ff + d_ff + j];
    float *din = up(in), *dout;
    CUDA_CHECK(cudaMalloc(&dout, ref.size() * 4));
    launch_swiglu(din, dout, rows, d_ff);
    report("swiglu (fused gate*up)", down(dout, ref.size()), ref);
    cudaFree(din); cudaFree(dout);
  }

  // ---- fused QKV split + RoPE + KV cache ----
  {
    int B = 2, T = 5, H = 4, Hkv = 2, D = 64, T_max = 16, pos0 = 3;
    float theta = 10000.f;
    int qkv_out = (H + 2 * Hkv) * D;
    auto qkv = randvec((size_t)B * T * qkv_out, rng);
    std::vector<float> ref_q((size_t)B * H * T * D), ref_k((size_t)B * Hkv * T_max * D, 0.f),
        ref_v((size_t)B * Hkv * T_max * D, 0.f);
    for (int b = 0; b < B; ++b)
      for (int t = 0; t < T; ++t) {
        const float *base = qkv.data() + ((size_t)b * T + t) * qkv_out;
        int pos = pos0 + t;
        for (int slot = 0; slot < H + 2 * Hkv; ++slot) {
          const float *src = base + slot * D;
          for (int p = 0; p < D / 2; ++p) {
            float inv = powf(theta, -(2.f * p) / D);
            float cs = cosf(pos * inv), sn = sinf(pos * inv);
            float x0 = src[p], x1 = src[p + D / 2];
            if (slot < H) {
              float *dst = ref_q.data() + (((size_t)b * H + slot) * T + t) * D;
              dst[p] = x0 * cs - x1 * sn;
              dst[p + D / 2] = x1 * cs + x0 * sn;
            } else if (slot < H + Hkv) {
              float *dst = ref_k.data() + (((size_t)b * Hkv + slot - H) * T_max + pos) * D;
              dst[p] = x0 * cs - x1 * sn;
              dst[p + D / 2] = x1 * cs + x0 * sn;
            } else {
              float *dst = ref_v.data() + (((size_t)b * Hkv + slot - H - Hkv) * T_max + pos) * D;
              dst[p] = x0;
              dst[p + D / 2] = x1;
            }
          }
        }
      }
    float *dqkv = up(qkv), *dq, *dk, *dv;
    CUDA_CHECK(cudaMalloc(&dq, ref_q.size() * 4));
    CUDA_CHECK(cudaMalloc(&dk, ref_k.size() * 4));
    CUDA_CHECK(cudaMalloc(&dv, ref_v.size() * 4));
    CUDA_CHECK(cudaMemset(dk, 0, ref_k.size() * 4));
    CUDA_CHECK(cudaMemset(dv, 0, ref_v.size() * 4));
    launch_qkv_rope_cache(dqkv, dq, dk, dv, B, T, H, Hkv, D, T_max, pos0, theta);
    report("qkv split + RoPE (q)", down(dq, ref_q.size()), ref_q, 1e-3f);
    report("qkv split + RoPE -> k cache", down(dk, ref_k.size()), ref_k, 1e-3f);
    report("qkv split -> v cache", down(dv, ref_v.size()), ref_v);
    cudaFree(dqkv); cudaFree(dq); cudaFree(dk); cudaFree(dv);
  }

  // ---- FlashAttention prefill (causal, GQA) vs. plain attention ----
  {
    int B = 2, H = 8, Hkv = 2, T = 70, T_max = 96, D = 64, pos0 = 0;
    auto q = randvec((size_t)B * H * T * D, rng);
    auto k = randvec((size_t)B * Hkv * T_max * D, rng);
    auto v = randvec((size_t)B * Hkv * T_max * D, rng);
    std::vector<float> ref((size_t)B * H * T * D), row(T);
    float scale = 1.f / sqrtf((float)D);
    for (int b = 0; b < B; ++b)
      for (int h = 0; h < H; ++h) {
        int hkv = h / (H / Hkv);
        const float *K = k.data() + ((size_t)b * Hkv + hkv) * T_max * D;
        const float *V = v.data() + ((size_t)b * Hkv + hkv) * T_max * D;
        for (int i = 0; i < T; ++i) {
          const float *Q = q.data() + (((size_t)b * H + h) * T + i) * D;
          float mx = -INFINITY;
          for (int j = 0; j <= i; ++j) {
            double s = 0;
            for (int d = 0; d < D; ++d) s += (double)Q[d] * K[(size_t)j * D + d];
            row[j] = (float)(s * scale);
            mx = fmaxf(mx, row[j]);
          }
          float sum = 0;
          for (int j = 0; j <= i; ++j) { row[j] = expf(row[j] - mx); sum += row[j]; }
          float *O = ref.data() + (((size_t)b * H + h) * T + i) * D;
          for (int d = 0; d < D; ++d) {
            double a = 0;
            for (int j = 0; j <= i; ++j) a += (double)row[j] * V[(size_t)j * D + d];
            O[d] = (float)(a / sum);
          }
        }
      }
    float *dq = up(q), *dk = up(k), *dv = up(v), *dout;
    CUDA_CHECK(cudaMalloc(&dout, ref.size() * 4));
    launch_flash_prefill(dq, dk, dv, dout, B, H, Hkv, T, T_max, D, pos0);
    report("flash prefill (causal, GQA)", down(dout, ref.size()), ref);

    // ---- decode: one query against a cache of length ctx ----
    int ctx = 70;
    std::vector<float> q1((size_t)B * H * D);
    for (size_t i = 0; i < q1.size(); ++i) q1[i] = q[i];
    std::vector<float> ref1((size_t)B * H * D), rowd(ctx);
    for (int b = 0; b < B; ++b)
      for (int h = 0; h < H; ++h) {
        int hkv = h / (H / Hkv);
        const float *K = k.data() + ((size_t)b * Hkv + hkv) * T_max * D;
        const float *V = v.data() + ((size_t)b * Hkv + hkv) * T_max * D;
        const float *Q = q1.data() + ((size_t)b * H + h) * D;
        float mx = -INFINITY;
        for (int j = 0; j < ctx; ++j) {
          double s = 0;
          for (int d = 0; d < D; ++d) s += (double)Q[d] * K[(size_t)j * D + d];
          rowd[j] = (float)(s * scale);
          mx = fmaxf(mx, rowd[j]);
        }
        float sum = 0;
        for (int j = 0; j < ctx; ++j) { rowd[j] = expf(rowd[j] - mx); sum += rowd[j]; }
        float *O = ref1.data() + ((size_t)b * H + h) * D;
        for (int d = 0; d < D; ++d) {
          double a = 0;
          for (int j = 0; j < ctx; ++j) a += (double)rowd[j] * V[(size_t)j * D + d];
          O[d] = (float)(a / sum);
        }
      }
    float *dq1 = up(q1), *dout1;
    CUDA_CHECK(cudaMalloc(&dout1, ref1.size() * 4));
    launch_flash_decode(dq1, dk, dv, dout1, B, H, Hkv, ctx, T_max, D);
    report("flash decode (split-K merge)", down(dout1, ref1.size()), ref1);
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dout);
    cudaFree(dq1); cudaFree(dout1);
  }

  // ---- embedding + merge_heads ----
  {
    int V = 200, d = 128, T = 6, B = 2, H = 4, D = d / H;
    auto table = randvec((size_t)V * d, rng);
    std::vector<int> ids(B * T);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = (int)((i * 37 + 3) % V);
    std::vector<float> ref((size_t)B * T * d);
    for (size_t t = 0; t < ids.size(); ++t)
      for (int j = 0; j < d; ++j) ref[t * d + j] = table[(size_t)ids[t] * d + j];
    float *dt = up(table), *dy;
    int *di;
    CUDA_CHECK(cudaMalloc(&di, ids.size() * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(di, ids.data(), ids.size() * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&dy, ref.size() * 4));
    launch_embedding(di, dt, dy, B * T, d);
    report("embedding gather", down(dy, ref.size()), ref);

    auto hm = randvec((size_t)B * H * T * D, rng);
    std::vector<float> refm(hm.size());
    for (int b = 0; b < B; ++b)
      for (int h = 0; h < H; ++h)
        for (int t = 0; t < T; ++t)
          for (int dd = 0; dd < D; ++dd)
            refm[((size_t)b * T + t) * H * D + h * D + dd] =
                hm[(((size_t)b * H + h) * T + t) * D + dd];
    float *dhm = up(hm), *dm;
    CUDA_CHECK(cudaMalloc(&dm, hm.size() * 4));
    launch_merge_heads(dhm, dm, B, T, H, D);
    report("merge_heads", down(dm, hm.size()), refm);
    cudaFree(dt); cudaFree(dy); cudaFree(di); cudaFree(dhm); cudaFree(dm);
  }

  // ---- sampling ----
  {
    int cols = 1001, k = 8;
    auto x = randvec(cols, rng);
    std::vector<int> order(cols);
    for (int i = 0; i < cols; ++i) order[i] = i;
    std::sort(order.begin(), order.end(),
              [&](int a, int b) { return x[a] != x[b] ? x[a] > x[b] : a < b; });
    float *dx = up(x), *dp;
    int *di;
    CUDA_CHECK(cudaMalloc(&di, k * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&dp, k * sizeof(float)));
    launch_argmax_rows(dx, di, 1, cols);
    int am;
    CUDA_CHECK(cudaMemcpy(&am, di, sizeof(int), cudaMemcpyDeviceToHost));
    printf("  %-32s %s\n", "argmax_rows",
           am == order[0] ? "PASS" : (++g_fail, "FAIL"));
    launch_topk_softmax(dx, dp, di, 1, cols, k, 1.0f);
    std::vector<int> gi(k);
    std::vector<float> gp(k);
    CUDA_CHECK(cudaMemcpy(gi.data(), di, k * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(gp.data(), dp, k * sizeof(float), cudaMemcpyDeviceToHost));
    bool ok = true;
    double psum = 0;
    for (int i = 0; i < k; ++i) { ok &= (gi[i] == order[i]); psum += gp[i]; }
    ok &= fabs(psum - 1.0) < 1e-5;
    // probabilities must match a CPU softmax over the same k logits
    double mx = x[order[0]], sum = 0;
    for (int i = 0; i < k; ++i) sum += exp(x[order[i]] - mx);
    for (int i = 0; i < k; ++i) ok &= fabs(gp[i] - exp(x[order[i]] - mx) / sum) < 1e-5;
    printf("  %-32s %s\n", "topk_softmax (k=8)", ok ? "PASS" : (++g_fail, "FAIL"));
    cudaFree(dx); cudaFree(di); cudaFree(dp);
  }

  printf(g_fail ? "\n%d test(s) FAILED\n" : "\nall tests passed\n", g_fail);
  return g_fail ? 1 : 0;
}
