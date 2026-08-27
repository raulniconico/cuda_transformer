# Vanilla Transformer in pure CUDA

A complete encoder–decoder Transformer — exactly the model of Vaswani et al.,
*Attention Is All You Need* (NeurIPS 2017) — written from scratch in CUDA C++.
No cuBLAS, no cuDNN, no CUTLASS, no PyTorch: every matrix multiply, softmax,
LayerNorm, activation and index permutation is a hand-written kernel in this
folder.

The goal of this folder is **clarity, not speed**. Each kernel is the textbook
formulation of its operation, documented with its algorithm and its source.
The `../modern` folder then rewrites the same model with the techniques that
have replaced these since 2017 (RMSNorm, RoPE, GQA, SwiGLU, FlashAttention,
KV cache, register-blocked GEMM) and measures the difference.

## Build & run

```bash
make                # builds ./transformer and ./test_kernels
make test           # kernel-by-kernel checks against CPU references
make run            # demo forward pass, greedy decode, benchmarks
```

The default build emits **PTX for `compute_90`** and lets the driver JIT it for
whatever GPU is installed, so it works on GPUs newer than the CUDA toolkit
(e.g. an sm_120 Blackwell part with CUDA 12.4). For a known GPU, prefer a real
SASS build:

```bash
make ARCHFLAGS="-arch=sm_86"
```

`transformer` accepts `--layers N --d-model N --heads N --d-ff N`.

## Files

| File | Contents |
|---|---|
| `common.cuh` | error checking, warp/block reductions (butterfly shuffle) |
| `kernels.cuh` | the launcher API every kernel exposes |
| `gemm.cu` | naive GEMM and shared-memory tiled batched GEMM (bias / `alpha` / `B^T` fused) |
| `softmax.cu` | 3-pass safe softmax with causal + padding masking fused in; row arg-max |
| `layernorm.cu` | two-pass LayerNorm |
| `activation.cu` | ReLU (the paper's FFN) and tanh-approximate GELU |
| `elementwise.cu` | residual add, `split_heads` / `merge_heads` 4-D permutations |
| `embedding.cu` | embedding gather, sinusoidal positional encoding |
| `attention.cu` | scaled dot-product multi-head attention (GEMM → softmax → GEMM) |
| `model.h`, `model.cu` | encoder/decoder layers, the two stacks, greedy decoding |
| `main.cu` | demo + benchmarks |
| `test_kernels.cu` | CPU reference tests for every kernel |
| `TECHNICAL_REPORT.md` | the full write-up: math, kernel-by-kernel algorithms, measurements |

## Model

Post-norm residual blocks, exactly as in the paper:

```
encoder layer:  x ← LN(x + SelfAttn(x));            x ← LN(x + FFN(x))
decoder layer:  x ← LN(x + MaskedSelfAttn(x));      x ← LN(x + CrossAttn(x, mem));
                x ← LN(x + FFN(x))
FFN(x)       =  max(0, x W1 + b1) W2 + b2
Attention    =  softmax(Q K^T / sqrt(d_k)) V
```

Embeddings are scaled by `sqrt(d_model)`, sinusoidal positions are added, and
the output projection is weight-tied with the embedding table (paper §3.4).
Weights are randomly initialised — this is an inference *engine*, not a trained
model, so the generated token ids in the demo are meaningless by construction
(a random-weight model happily emits the same id forever).

## Test results

```
gemm tiled (B^T, bias, a)    max rel err = 3.674e-06   PASS
gemm naive                   max rel err = 2.414e-06   PASS
gemm tiled (B, no bias)      max rel err = 2.414e-06   PASS
gemm batched (strided)       max rel err = 6.938e-07   PASS
layernorm                    max rel err = 2.605e-07   PASS
relu                         max rel err = 0.000e+00   PASS
gelu                         max rel err = 8.278e-08   PASS
softmax (causal mask)        max rel err = 1.801e-07   PASS
split_heads                  max rel err = 0.000e+00   PASS
merge_heads (roundtrip)      max rel err = 0.000e+00   PASS
multi_head_attention         max rel err = 4.093e-07   PASS
embedding + sinusoidal PE    max rel err = 2.559e-07   PASS
argmax_rows                  max rel err = 0.000e+00   PASS
```

## What this folder is deliberately bad at

These are not oversights; they are the 2017 design, and they are what
`../modern` fixes:

* **The `T×T` score matrix is materialised in HBM** — 32 MB at `T=1024`,
  written and read three times. Attention memory grows as `O(T²)`.
* **No KV cache** — greedy decoding re-runs the whole decoder over the whole
  prefix at every step, so generating `n` tokens costs `O(n³·d)` instead of
  `O(n²·d)`.
* **fp32 everywhere, no tensor cores** — the GEMMs run on the FP32 CUDA cores.
* **One output element per GEMM thread** — bounded by shared-memory bandwidth;
  see the measurement discussion in the technical report.

## References

1. Vaswani et al., *Attention Is All You Need*, NeurIPS 2017. arXiv:1706.03762
2. Ba, Kiros & Hinton, *Layer Normalization*, arXiv:1607.06450
3. Hendrycks & Gimpel, *Gaussian Error Linear Units*, arXiv:1606.08415
4. Milakov & Gimelshein, *Online normalizer calculation for softmax*, arXiv:1805.02867
5. Harris, *Optimizing Parallel Reduction in CUDA*, NVIDIA (2007)
6. Volkov & Demmel, *Benchmarking GPUs to Tune Dense Linear Algebra*, SC'08
7. NVIDIA, *CUDA C++ Programming Guide* (shared memory, grid-stride loops)
