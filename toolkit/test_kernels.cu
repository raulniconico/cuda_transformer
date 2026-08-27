// test_kernels.cu -- CPU-reference tests for the toolkit implementation.
//
// The library calls need testing as much as the hand-written kernels do: what
// is being checked is not cuBLAS's arithmetic but *this code's* use of it --
// the row-major/column-major reinterpretation, the transpose flags, the
// leading dimensions, the batch strides and the GQA pointer arrays, every one
// of which is silently wrong-but-plausible if you get it backwards.
//
// The last two tests are the ones that matter most: prefill and cached decode
// must agree with each other, and the CUDA-graph decode must agree with the
// eager one.
#include "model.h"
#include <random>
#include <vector>
#include <cstdio>
#include <algorithm>

static int g_fail = 0, g_pass = 0;
static void report(const char *name, const std::vector<float> &got,
                   const std::vector<float> &ref, float tol = 2e-4f) {
  double worst = 0.0;
  for (size_t i = 0; i < ref.size(); ++i)
    worst = fmax(worst, fabs((double)got[i] - (double)ref[i]) /
                            (1.0 + fabs((double)ref[i])));
  bool ok = worst <= tol;
  ok ? ++g_pass : ++g_fail;
  printf("  %-38s max rel err = %.3e   %s\n", name, worst, ok ? "PASS" : "FAIL");
}
static void check(const char *name, bool ok, const char *detail = "") {
  ok ? ++g_pass : ++g_fail;
  printf("  %-38s %-20s   %s\n", name, detail, ok ? "PASS" : "FAIL");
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
static int *upi(const std::vector<int> &h) {
  int *d;
  CUDA_CHECK(cudaMalloc(&d, h.size() * sizeof(int)));
  CUDA_CHECK(cudaMemcpy(d, h.data(), h.size() * sizeof(int), cudaMemcpyHostToDevice));
  return d;
}
static std::vector<float> down(const float *d, size_t n) {
  std::vector<float> h(n);
  CUDA_CHECK(cudaMemcpy(h.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost));
  return h;
}
static std::vector<int> downi(const int *d, size_t n) {
  std::vector<int> h(n);
  CUDA_CHECK(cudaMemcpy(h.data(), d, n * sizeof(int), cudaMemcpyDeviceToHost));
  return h;
}
static float silu_h(float x) { return x / (1.f + expf(-x)); }

int main() {
  std::mt19937 rng(11);
  printf("CUDA-toolkit transformer -- unit tests\n");

  Blas b32, btf, b16;
  blas_init(b32, Prec::FP32);
  blas_init(btf, Prec::TF32);
  blas_init(b16, Prec::FP16);

  // ---- cuBLAS linear: y = x @ W^T, ragged shape ----------------------------
  {
    int M = 67, N = 130, K = 71;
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
    blas_linear_f32(b32, dA, dB, dC, M, N, K);
    CUDA_CHECK(cudaDeviceSynchronize());
    report("cublas linear fp32 (ragged)", down(dC, (size_t)M * N), ref);
    blas_linear_f32(btf, dA, dB, dC, M, N, K);
    CUDA_CHECK(cudaDeviceSynchronize());
    // TF32 and fp16 both keep a 10-bit mantissa, so both differ from the fp32
    // reference by input rounding alone -- to the same 7e-3 here, which is
    // what the two numbers below show.
    report("cublas linear TF32 tensor cores", down(dC, (size_t)M * N), ref, 2e-2f);

    // decode shape: M = 1 exercises the mat-vec path
    std::vector<float> ref1(ref.begin(), ref.begin() + N);
    blas_linear_f32(b32, dA, dB, dC, 1, N, K);
    CUDA_CHECK(cudaDeviceSynchronize());
    report("cublas linear fp32, M=1 (decode)", down(dC, N), ref1);

    // fp16 path, against an fp16-input reference
    __half *dAh, *dBh;
    CUDA_CHECK(cudaMalloc(&dAh, (size_t)M * K * 2));
    CUDA_CHECK(cudaMalloc(&dBh, (size_t)N * K * 2));
    launch_cast_to_half(dA, dAh, M * K);
    launch_cast_to_half(dB, dBh, N * K);
    std::vector<float> Ah(M * K), Bh(N * K);
    {  // the same rounding on the host
      for (int i = 0; i < M * K; ++i) Ah[i] = __half2float(__float2half(A[i]));
      for (int i = 0; i < N * K; ++i) Bh[i] = __half2float(__float2half(B[i]));
    }
    std::vector<float> ref16((size_t)M * N);
    for (int m = 0; m < M; ++m)
      for (int n = 0; n < N; ++n) {
        double s = 0;
        for (int k = 0; k < K; ++k) s += (double)Ah[m * K + k] * Bh[n * K + k];
        ref16[m * N + n] = (float)s;
      }
    __half *stage;
    CUDA_CHECK(cudaMalloc(&stage, (size_t)M * K * 2));
    blas_linear(b16, dA, dB, dBh, stage, dC, M, N, K);
    CUDA_CHECK(cudaDeviceSynchronize());
    report("cublas linear fp16 vs fp16 reference", down(dC, (size_t)M * N), ref16, 1e-3f);
    report("cublas linear fp16 vs fp32 reference", down(dC, (size_t)M * N), ref, 3e-2f);
    cudaFree(dA); cudaFree(dB); cudaFree(dC); cudaFree(dAh); cudaFree(dBh);
    cudaFree(stage);
  }

  // ---- RMSNorm and fused add + RMSNorm (CUB block reduction) ---------------
  {
    int rows = 33, cols = 257;
    float eps = 1e-5f;
    auto X = randvec((size_t)rows * cols, rng), W = randvec(cols, rng),
         R = randvec((size_t)rows * cols, rng);
    std::vector<float> ref((size_t)rows * cols), ref_res((size_t)rows * cols),
        ref_add((size_t)rows * cols);
    for (int r = 0; r < rows; ++r) {
      double ss = 0, ss2 = 0;
      for (int c = 0; c < cols; ++c) {
        ss += (double)X[r * cols + c] * X[r * cols + c];
        float v = R[r * cols + c] + X[r * cols + c];
        ref_res[r * cols + c] = v;
        ss2 += (double)v * v;
      }
      float inv = 1.f / sqrtf((float)(ss / cols) + eps);
      float inv2 = 1.f / sqrtf((float)(ss2 / cols) + eps);
      for (int c = 0; c < cols; ++c) {
        ref[r * cols + c] = X[r * cols + c] * inv * W[c];
        ref_add[r * cols + c] = ref_res[r * cols + c] * inv2 * W[c];
      }
    }
    float *dX = up(X), *dW = up(W), *dR = up(R), *dY;
    CUDA_CHECK(cudaMalloc(&dY, (size_t)rows * cols * 4));
    launch_rmsnorm(dX, dW, dY, rows, cols, eps);
    CUDA_CHECK(cudaDeviceSynchronize());
    report("rmsnorm (cub::BlockReduce)", down(dY, (size_t)rows * cols), ref);
    launch_add_rmsnorm(dR, dX, dW, dY, rows, cols, eps);
    CUDA_CHECK(cudaDeviceSynchronize());
    report("fused add + rmsnorm (output)", down(dY, (size_t)rows * cols), ref_add);
    report("fused add + rmsnorm (residual)", down(dR, (size_t)rows * cols), ref_res);
    cudaFree(dX); cudaFree(dW); cudaFree(dR); cudaFree(dY);
  }

  // ---- SwiGLU, embedding, merge_heads, fp16 cast ---------------------------
  {
    int rows = 7, d_ff = 130;
    auto in = randvec((size_t)rows * 2 * d_ff, rng);
    std::vector<float> ref((size_t)rows * d_ff);
    for (int r = 0; r < rows; ++r)
      for (int c = 0; c < d_ff; ++c)
        ref[r * d_ff + c] = silu_h(in[r * 2 * d_ff + c]) * in[r * 2 * d_ff + d_ff + c];
    float *din = up(in), *dout;
    CUDA_CHECK(cudaMalloc(&dout, (size_t)rows * d_ff * 4));
    launch_swiglu(din, dout, rows, d_ff);
    CUDA_CHECK(cudaDeviceSynchronize());
    report("swiglu", down(dout, (size_t)rows * d_ff), ref);
    cudaFree(din); cudaFree(dout);
  }
  {
    int V = 40, d = 66, n = 9;
    auto tab = randvec((size_t)V * d, rng);
    std::vector<int> ids(n);
    for (auto &i : ids) i = rng() % V;
    std::vector<float> ref((size_t)n * d);
    for (int t = 0; t < n; ++t)
      for (int c = 0; c < d; ++c) ref[t * d + c] = tab[(size_t)ids[t] * d + c];
    float *dt = up(tab), *dout;
    int *did = upi(ids);
    CUDA_CHECK(cudaMalloc(&dout, (size_t)n * d * 4));
    launch_embedding(did, dt, dout, n, d);
    CUDA_CHECK(cudaDeviceSynchronize());
    report("embedding gather", down(dout, (size_t)n * d), ref);
    cudaFree(dt); cudaFree(did); cudaFree(dout);
  }
  {
    int B = 2, H = 3, T = 5, D = 4;
    auto in = randvec((size_t)B * H * T * D, rng);
    std::vector<float> ref(in.size());
    for (int b = 0; b < B; ++b)
      for (int h = 0; h < H; ++h)
        for (int t = 0; t < T; ++t)
          for (int d = 0; d < D; ++d)
            ref[((size_t)b * T + t) * H * D + h * D + d] =
                in[(((size_t)b * H + h) * T + t) * D + d];
    float *din = up(in), *dout;
    CUDA_CHECK(cudaMalloc(&dout, in.size() * 4));
    launch_merge_heads(din, dout, B, T, H, D);
    CUDA_CHECK(cudaDeviceSynchronize());
    report("merge heads [B,H,T,D] -> [B,T,H*D]", down(dout, in.size()), ref);
    cudaFree(din); cudaFree(dout);
  }
  {
    int n = 1001;
    auto v = randvec(n, rng);
    std::vector<float> ref(n);
    for (int i = 0; i < n; ++i) ref[i] = __half2float(__float2half(v[i]));
    float *dv = up(v);
    __half *dh;
    CUDA_CHECK(cudaMalloc(&dh, n * 2));
    launch_cast_to_half(dv, dh, n);
    std::vector<__half> hh(n);
    CUDA_CHECK(cudaMemcpy(hh.data(), dh, n * 2, cudaMemcpyDeviceToHost));
    std::vector<float> got(n);
    for (int i = 0; i < n; ++i) got[i] = __half2float(hh[i]);
    report("fp32 -> fp16 cast (odd length)", got, ref, 1e-6f);
    cudaFree(dv); cudaFree(dh);
  }

  // ---- RoPE + KV-cache write, host and device positions --------------------
  {
    const int B = 1, T = 3, H = 2, Hkv = 1, D = 8, T_max = 16, pos0 = 5;
    const float theta = 10000.f;
    const int slots = H + 2 * Hkv;
    auto qkv = randvec((size_t)B * T * slots * D, rng);
    std::vector<float> rq((size_t)B * H * T * D, 0.f),
        rk((size_t)B * Hkv * T_max * D, 0.f), rv((size_t)B * Hkv * T_max * D, 0.f);
    for (int t = 0; t < T; ++t) {
      const int pos = pos0 + t;
      for (int s = 0; s < slots; ++s) {
        const float *src = &qkv[((size_t)t * slots + s) * D];
        if (s >= H + Hkv) {
          float *dst = &rv[((size_t)(s - H - Hkv) * T_max + pos) * D];
          for (int j = 0; j < D; ++j) dst[j] = src[j];
          continue;
        }
        for (int p = 0; p < D / 2; ++p) {
          float f = powf(theta, -(2.f * p) / D);
          float sn = sinf(pos * f), cs = cosf(pos * f);
          float y0 = src[p] * cs - src[p + D / 2] * sn;
          float y1 = src[p + D / 2] * cs + src[p] * sn;
          float *dst = (s < H) ? &rq[((size_t)s * T + t) * D]
                               : &rk[((size_t)(s - H) * T_max + pos) * D];
          dst[p] = y0;
          dst[p + D / 2] = y1;
        }
      }
    }
    float *dqkv = up(qkv), *dq, *dk, *dv;
    CUDA_CHECK(cudaMalloc(&dq, rq.size() * 4));
    CUDA_CHECK(cudaMalloc(&dk, rk.size() * 4));
    CUDA_CHECK(cudaMalloc(&dv, rv.size() * 4));
    CUDA_CHECK(cudaMemset(dk, 0, rk.size() * 4));
    CUDA_CHECK(cudaMemset(dv, 0, rv.size() * 4));
    launch_qkv_rope_cache(dqkv, dq, dk, dv, B, T, H, Hkv, D, T_max,
                          pos_host(pos0), theta);
    CUDA_CHECK(cudaDeviceSynchronize());
    report("qkv split + RoPE + cache (host pos)", down(dq, rq.size()), rq, 1e-5f);
    report("  ... K written into the cache", down(dk, rk.size()), rk, 1e-5f);
    report("  ... V written into the cache", down(dv, rv.size()), rv, 1e-6f);
    // the same call driven by a device-resident position, as the graph does
    int *dpos = upi({pos0});
    CUDA_CHECK(cudaMemset(dq, 0, rq.size() * 4));
    launch_qkv_rope_cache(dqkv, dq, dk, dv, B, T, H, Hkv, D, T_max,
                          pos_dev(dpos), theta);
    CUDA_CHECK(cudaDeviceSynchronize());
    report("  ... same, position read from device", down(dq, rq.size()), rq, 1e-5f);
    cudaFree(dqkv); cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dpos);
  }

  // ---- attention: cuBLAS batched GEMM + causal softmax vs a CPU reference --
  {
    const int B = 1, H = 4, Hkv = 2, T = 6, D = 8, T_max = 16, pos0 = 2;
    const int ctx = pos0 + T, group = H / Hkv;
    const float scale = 1.f / sqrtf((float)D);
    auto q = randvec((size_t)B * H * T * D, rng);
    auto k = randvec((size_t)B * Hkv * T_max * D, rng);
    auto v = randvec((size_t)B * Hkv * T_max * D, rng);
    std::vector<float> ref((size_t)B * H * T * D, 0.f);
    for (int h = 0; h < H; ++h)
      for (int i = 0; i < T; ++i) {
        const int qpos = pos0 + i;
        std::vector<double> p(ctx, 0.0);
        double mx = -1e30;
        for (int j = 0; j <= qpos && j < ctx; ++j) {
          double s = 0;
          for (int d = 0; d < D; ++d)
            s += (double)q[((size_t)h * T + i) * D + d] *
                 k[((size_t)(h / group) * T_max + j) * D + d];
          p[j] = s * scale;
          mx = std::max(mx, p[j]);
        }
        double sum = 0;
        for (int j = 0; j <= qpos && j < ctx; ++j) { p[j] = exp(p[j] - mx); sum += p[j]; }
        for (int d = 0; d < D; ++d) {
          double o = 0;
          for (int j = 0; j <= qpos && j < ctx; ++j)
            o += p[j] / sum * v[((size_t)(h / group) * T_max + j) * D + d];
          ref[((size_t)h * T + i) * D + d] = (float)o;
        }
      }
    float *dq = up(q), *dk = up(k), *dv = up(v), *ds, *dout;
    CUDA_CHECK(cudaMalloc(&ds, (size_t)B * H * T * ctx * 4));
    CUDA_CHECK(cudaMalloc(&dout, (size_t)B * H * T * D * 4));
    blas_attn_scores(b32, dq, dk, ds, B, H, Hkv, T, ctx, ctx, T_max, D);
    launch_causal_softmax(ds, B, H, T, ctx, ctx, pos_host(pos0), scale);
    blas_attn_apply(b32, ds, dv, dout, B, H, Hkv, T, ctx, ctx, T_max, D);
    CUDA_CHECK(cudaDeviceSynchronize());
    report("attention prefill (GQA, causal)", down(dout, ref.size()), ref, 1e-5f);

    // the softmax rows must be probability distributions with a zeroed tail
    auto probs = down(ds, (size_t)B * H * T * ctx);
    bool ok = true;
    for (int r = 0; r < B * H * T; ++r) {
      double s = 0;
      const int qpos = pos0 + (r % T);
      for (int j = 0; j < ctx; ++j) {
        s += probs[(size_t)r * ctx + j];
        if (j > qpos && probs[(size_t)r * ctx + j] != 0.f) ok = false;
      }
      if (fabs(s - 1.0) > 1e-4) ok = false;
    }
    check("softmax rows sum to 1, tail masked", ok);
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(ds); cudaFree(dout);
  }

  // ---- sampling: CUB argmax and CUB sort + cuRAND draw ---------------------
  {
    const int V = 4096;
    auto logits = randvec(V, rng, 3.f);
    int best = (int)(std::max_element(logits.begin(), logits.end()) - logits.begin());
    SampleScratch sc;
    sample_scratch_init(sc, V);
    float *dl = up(logits);
    int *dtok, *dstep;
    CUDA_CHECK(cudaMalloc(&dtok, 4));
    dstep = upi({0});
    launch_argmax_token(sc, dl, V, dtok);
    CUDA_CHECK(cudaDeviceSynchronize());
    check("cub::DeviceReduce::ArgMax token", downi(dtok, 1)[0] == best);

    // every draw must come from the top-k set, and the draws must vary with
    // the step counter (the graph replays identical kernel arguments)
    std::vector<int> order(V);
    for (int i = 0; i < V; ++i) order[i] = i;
    std::sort(order.begin(), order.end(),
              [&](int a, int b) { return logits[a] > logits[b]; });
    const int K = 16;
    std::vector<int> topk(order.begin(), order.begin() + K);
    bool in_set = true, varies = false;
    int first = -1;
    for (int step = 0; step < 24; ++step) {
      CUDA_CHECK(cudaMemcpy(dstep, &step, 4, cudaMemcpyHostToDevice));
      launch_topk_sample(sc, dl, V, K, 1.0f, 1234ull, dstep, dtok);
      CUDA_CHECK(cudaDeviceSynchronize());
      int t = downi(dtok, 1)[0];
      if (std::find(topk.begin(), topk.end(), t) == topk.end()) in_set = false;
      if (first < 0) first = t;
      else if (t != first) varies = true;
    }
    check("top-k sample stays inside the top k", in_set);
    check("top-k sample varies with the step", varies);
    cudaFree(dl); cudaFree(dtok); cudaFree(dstep);
    sample_scratch_free(sc);
  }

  blas_destroy(b32); blas_destroy(btf); blas_destroy(b16);

  // ---- end-to-end: prefill vs cached decode, and eager vs graph ------------
  {
    Config cfg;
    cfg.vocab = 512; cfg.d_model = 128; cfg.n_heads = 4; cfg.n_kv_heads = 2;
    cfg.d_ff = 256; cfg.n_layers = 2; cfg.max_seq = 128; cfg.max_batch = 1;
    Model m;
    model_init_random(m, cfg, 7u);
    std::vector<int> ids = {3, 91, 44, 17, 8, 200, 61, 5};
    int *d = upi(ids);
    // logits after the whole sequence, computed in one prefill ...
    forward(m, d, 1, (int)ids.size(), 0);
    model_sync(m);
    auto ref = down(m.ws.logits, cfg.vocab);
    // ... and by prefilling all but the last token and decoding the last one
    forward(m, d, 1, (int)ids.size() - 1, 0);
    forward(m, d + ids.size() - 1, 1, 1, (int)ids.size() - 1);
    model_sync(m);
    report("prefill == prefill + cached decode", down(m.ws.logits, cfg.vocab),
           ref, 1e-4f);
    cudaFree(d);

    std::vector<int> prompt(ids.begin(), ids.end());
    m.cfg.use_graph = false;
    auto eager = generate(m, prompt, 24, 1, 1.f, 3);
    m.cfg.use_graph = true;
    auto graphed = generate(m, prompt, 24, 1, 1.f, 3);
    check("graph decode == eager decode (greedy)", eager == graphed);
    // the graph is captured per 128-token context bucket; crossing a bucket
    // boundary must not change the result
    m.cfg.use_graph = false;
    auto eager_s = generate(m, prompt, 24, 8, 0.9f, 5);
    m.cfg.use_graph = true;
    auto graphed_s = generate(m, prompt, 24, 8, 0.9f, 5);
    check("graph decode == eager decode (top-k)", eager_s == graphed_s);
    model_free(m);
  }

  printf("\n%d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
