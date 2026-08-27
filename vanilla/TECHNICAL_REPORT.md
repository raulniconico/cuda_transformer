# Technical Report — A Vanilla Transformer in Pure CUDA

**Scope.** A from-scratch CUDA C++ implementation of the encoder–decoder
Transformer of Vaswani et al. (2017), with no BLAS/DNN library of any kind.
This report states the mathematics of each operation, the parallel algorithm
each kernel uses, why that algorithm was chosen, the cost model, and the
measurements taken on the development machine.

Hardware used for all numbers below: **NVIDIA GeForce RTX 5060 Laptop GPU**
(sm_120, 26 SMs, 7.5 GB), CUDA 12.4, fp32, PTX JIT from `compute_90`.

---

## 1. The model

### 1.1 Forward equations

For an input token sequence `s` of length `T`:

```
h⁰ = sqrt(d_model) · E[s] + PE               (§3.4, §3.5)

encoder layer ℓ:
    h ← LayerNorm(h + MHA(h, h, h))          (post-norm, §3.1)
    h ← LayerNorm(h + FFN(h))

decoder layer ℓ:
    y ← LayerNorm(y + MHA_causal(y, y, y))
    y ← LayerNorm(y + MHA(y, h_enc, h_enc))  (cross-attention)
    y ← LayerNorm(y + FFN(y))

logits = y Eᵀ                                (weight tying, §3.4)
```

with

```
MHA(Q,K,V)   = Concat(head₁ … head_H) W_O,  head_i = Attn(QW_Qⁱ, KW_Kⁱ, VW_Vⁱ)
Attn(Q,K,V)  = softmax(QKᵀ / sqrt(d_k)) V                        (§3.2.1)
FFN(x)       = max(0, xW₁ + b₁) W₂ + b₂                          (§3.3, eq. 2)
LayerNorm(x) = γ ⊙ (x − μ) / sqrt(σ² + ε) + β
PE[p, 2i]    = sin(p / 10000^(2i/d)),  PE[p, 2i+1] = cos(p / 10000^(2i/d))
```

Two details that are easy to get wrong and are implemented exactly as
specified: (a) **post-norm** — the LayerNorm sits *after* the residual add,
which is the 2017 formulation (pre-norm is a later change, Xiong et al. 2020);
(b) the **1/sqrt(d_k)** scale — for unit-variance `q,k` the dot product over
`d_k` terms has variance `d_k`, and without the rescale the softmax saturates
towards a one-hot as `d_k` grows and its gradient vanishes (§3.2.1, footnote 4).

### 1.2 Tensor layouts

Everything is row-major fp32.

| Tensor | Shape |
|---|---|
| activations | `[B·T, d_model]` |
| weights (`nn.Linear` convention) | `[d_out, d_in]`, used through the `Bᵀ` GEMM path |
| head-major Q/K/V | `[B, H, T, D]`, `D = d_model / H` |
| scores | `[B, H, T_q, T_k]` |

The `[B,T,H·D] ↔ [B,H,T,D]` conversion is a real kernel (`split_heads` /
`merge_heads`) rather than a view, because the batched GEMM requires each
`(batch, head)` slice to be a contiguous `[T, D]` matrix.

---

## 2. Kernel catalogue

Every kernel is documented in the source at its definition. This table is the
index; §3 expands the three that carry the interesting algorithms.

| Kernel | File | Algorithm | Reference |
|---|---|---|---|
| `warp_reduce_sum/max` | `common.cuh` | butterfly (XOR-shuffle) reduction, 5 rounds, registers only | Harris 2007; NVIDIA "Faster Parallel Reductions on Kepler" 2014 |
| `block_reduce<IS_MAX>` | `common.cuh` | two-stage: warp shuffles → shared staging → warp 0 reduces | ibid. |
| `gemm_naive_kernel` | `gemm.cu` | one thread per output element, serial K loop; arithmetic intensity 1 flop/load | CUDA C++ Prog. Guide |
| `gemm_tiled_kernel<TS>` | `gemm.cu` | shared-memory blocked GEMM, `TS×TS` tiles, `+1` bank-conflict padding, fused `alpha`/bias/`Bᵀ`/batch-stride | Volkov & Demmel SC'08; Kirk & Hwu ch. 4–5 |
| `softmax_kernel` | `softmax.cu` | 3-pass safe softmax (max → Σexp → normalise) with causal & padding masks fused | Milakov & Gimelshein 2018; Vaswani §3.2.1 |
| `argmax_rows_kernel` | `softmax.cu` | block reduction over (value, index) pairs, ties → lowest index | Harris 2007 |
| `layernorm_kernel` | `layernorm.cu` | two-pass mean/variance by block reduction, then affine map | Ba et al. 2016; Chan/Golub/LeVeque 1983 |
| `relu_kernel` | `activation.cu` | grid-stride pointwise `max(0,x)` | Vaswani §3.3 |
| `gelu_kernel` | `activation.cu` | grid-stride tanh-approximate GELU | Hendrycks & Gimpel 2016 |
| `add_residual_kernel` | `elementwise.cu` | grid-stride `x += res` | Harris, "grid-stride loops" 2013 |
| `split_heads` / `merge_heads` | `elementwise.cu` | 4-D index permutation, `D`-major indexing keeps both sides coalesced | Vaswani §3.2.2; Ruetsch & Micikevicius 2009 |
| `embedding_kernel` | `embedding.cu` | coalesced gather + `sqrt(d_model)` scale | Vaswani §3.4 |
| `add_sinusoidal_pe_kernel` | `embedding.cu` | on-the-fly `sin/cos` per (pos, feature); no table | Vaswani §3.5 |
| `multi_head_attention` | `attention.cu` | composition: batched `QKᵀ` GEMM → masked softmax → batched `PV` GEMM | Vaswani §3.2 |

---

## 3. The three algorithms that matter

### 3.1 Tiled GEMM

**Problem.** `C[M,N] = A[M,K] · B[K,N]` does `2MNK` flops. The naive kernel
performs `2MNK` global loads, i.e. **1 flop per 4-byte load**; at any realistic
size it cannot be anything but bandwidth-bound.

**Algorithm (blocking).** Cut `C` into `TS×TS` tiles, one per thread block.
Walk `K` in chunks of `TS`. Per chunk: every thread stages one element of an
`A` tile and one of a `B` tile into shared memory, `__syncthreads()`, then each
thread accumulates the `TS` products its output needs out of shared memory,
`__syncthreads()` again. Each staged element is read `TS` times, so global
traffic falls to `2MNK/TS` words and arithmetic intensity rises to `TS`
flops/load. With `TS = 32` that is a 32× reduction in DRAM traffic.

**Two implementation points.**

* *Bank-conflict padding.* Shared memory is 32 banks × 4 B. An unpadded
  `[32][32]` float tile puts an entire column in one bank, so the column-wise
  read `Bs[k][tx]` would serialise 32-ways. Declaring `[TS][TS+1]` skews each
  row by one bank and removes the conflict.
* *Zero-padding instead of branching.* Out-of-range stages write `0.0f`, so the
  inner loop is branch-free and fully unrollable for ragged `M/N/K`.

**Fused epilogue.** `alpha` (attention's `1/sqrt(d_k)`), a broadcast `bias` row,
a `trans_b` flag (reads `B` as `[N,K]`, i.e. the `nn.Linear` weight layout —
this is also how `QKᵀ` is computed without a transpose kernel), and a
`blockIdx.z` batch axis with per-operand strides (stride 0 broadcasts a weight
over the batch). One kernel therefore serves every matmul in the model:
projections, FFN, `QKᵀ`, `PV`, and the tied LM head.

**Measurement, and an honest negative result.**

| N (N³ GEMM) | naive | tiled | speedup |
|---|---|---|---|
| 256 | 0.032 ms / 1044 GF/s | 0.044 ms / 759 GF/s | 0.73× |
| 512 | 0.238 ms / 1126 GF/s | 0.288 ms / 932 GF/s | 0.83× |
| 1024 | 1.902 ms / 1129 GF/s | 2.369 ms / 907 GF/s | 0.80× |
| 2048 | 15.21 ms / 1129 GF/s | 18.57 ms / 925 GF/s | 0.82× |
| 4096 | 126.0 ms / 1091 GF/s | 157.4 ms / 873 GF/s | 0.80× |

The textbook kernel **loses**, and it keeps losing at 4096³ where the operands
are far too large for L2, so this is not a caching artefact. The explanation is
structural: with one output element per thread the inner loop issues **two
shared-memory loads per FMA**, so the kernel is limited by *shared-memory*
bandwidth, not DRAM — while the naive kernel's reuse (a broadcast `A` read and
a coalesced `B` read per warp) is now served for free by a cache hierarchy that
did not exist when this optimisation was written.

The fix is not more shared memory; it is **register blocking** — give each
thread a `TM×TN` micro-tile so each staged value is reused `TM+TN` times out of
*registers*, which drops the load-to-FMA ratio below 1. That is implemented and
measured in `../modern/gemm.cu`, and this negative result is precisely its
motivation. Keeping the naive-vs-tiled comparison here, unflattering as it is,
is more useful than quoting a speedup from a 2008 GPU.

### 3.2 Safe softmax with fused masking

**Problem.** `exp(x)` overflows fp32 above `x ≈ 88`. Softmax is shift-invariant,
so subtract the row max first:

```
y_j = exp(x_j − m) / Σ_i exp(x_i − m),   m = max_i x_i
```

**Algorithm (3-pass).** One block per row.
1. Block reduction → `m`.
2. Block reduction → `l = Σ exp(x−m)`; the exponentials are written back in
   place so pass 3 does not recompute them.
3. Scale by `1/l`.

**Fused masking** — no mask tensor is ever allocated or read:
* *causal*: key `j` is visible to query `i` iff `j ≤ i + (T_k − T_q)`. The
  offset makes one kernel correct both for prefill (`T_q = T_k`) and for
  incremental decoding (`T_q = 1`, `T_k` = cache length, all keys visible).
* *padding*: keys with index `≥ valid_k` are dropped.

Masked positions take the `exp(−∞) = 0` branch and are written as exact zeros,
identical to adding a `−1e9` mask matrix but at zero memory cost. A fully
masked row yields `l = 0` and is written as all zeros rather than NaN.

This kernel sits at the top of Milakov & Gimelshein's pass-count taxonomy; the
*online* (single-pass) formulation it leads to is implemented in
`../modern/flash_attn.cu`.

### 3.3 Unfused multi-head attention

`multi_head_attention()` is three launches per (batch, head) block:

```
1. gemm(trans_b=true,  alpha=1/sqrt(D)) :  S = Q Kᵀ / sqrt(D)   [B·H, T_q, T_k]
2. masked_softmax(S)                    :  P = softmax(S)        in place
3. gemm(trans_b=false)                  :  O = P V               [B·H, T_q, D]
```

The batch axis is `B·H`; each `(batch, head)` pair is an independent matrix
product, which is exactly what the `blockIdx.z` batching in `gemm.cu` provides.
`Kᵀ` needs no transpose kernel — it *is* the `trans_b` path.

**The cost this formulation pays.** `S` is written to HBM, read by the softmax,
written again, and read by step 3: `O(T²)` memory and four `T²` HBM passes.

| T (B=1, H=8, D=64, causal) | time | `S` footprint |
|---|---|---|
| 128 | 0.052 ms | 0.50 MB |
| 256 | 0.182 ms | 2.00 MB |
| 512 | 0.766 ms | 8.00 MB |
| 1024 | 3.256 ms | 32.00 MB |

Time grows ~4× per doubling of `T`, i.e. strictly quadratic — memory and
compute scale together because nothing is fused. This is the single largest
gap between this folder and `../modern`.

---

## 4. Numerical validation

`test_kernels.cu` checks every kernel against an independent CPU reference
(GEMM references accumulate in `double`), using awkward, non-power-of-two
shapes (`M=67, N=130, K=71`; `cols=257`; `T=65`; `n=4097`) so that ragged tiles,
partial warps and multi-pass reduction tails are all exercised.

| Kernel | max relative error |
|---|---|
| `gemm` tiled, `Bᵀ` + bias + alpha | 3.7e-06 |
| `gemm` naive | 2.4e-06 |
| `gemm` batched, strided | 6.9e-07 |
| `layernorm` | 2.6e-07 |
| `relu` / `gelu` | 0 / 8.3e-08 |
| `softmax` (causal) | 1.8e-07 |
| `split_heads` / `merge_heads` | 0 / 0 |
| `multi_head_attention` | 4.1e-07 |
| `embedding` + sinusoidal PE | 2.6e-07 |
| `argmax_rows` | exact |

All within fp32 round-off for the reduction lengths involved. The two
"fast-math" intrinsics used (`__expf` in softmax, `__powf`/`__sincosf` in the
positional encoding) are the only sources of error above ~1e-7, and both stay
under 1e-6 relative.

---

## 5. End-to-end behaviour

Default demo config: `vocab=1024, d_model=256, H=4, d_ff=1024, layers=2`.

```
encoder+decoder forward, B=2 T=32 : 1.098 ms  (58.3k tok/s)
greedy decode, 16 steps, full recompute : 10.67 ms
```

Per generated token the decode loop costs ~0.67 ms and *rises* with the prefix
length, because there is no KV cache: step `t` re-runs the entire decoder stack
over all `t` positions. Total work to emit `n` tokens is `Σ_t O(t² d + t d²)`
= `O(n³d + n²d²)`. With a cache it would be `O(n²d + nd²)`.

Generated ids repeat (`867 867 …`) — expected and meaningless: the weights are
random, so the argmax over an essentially constant logit vector is constant.
This is an inference engine, not a trained model.

---

## 6. Known limitations (all deliberate; all addressed in `../modern`)

| Limitation | Consequence | Fixed by |
|---|---|---|
| Score matrix materialised in HBM | `O(T²)` memory, 4 HBM passes | FlashAttention tiling + online softmax |
| No KV cache | `O(n³)` decode | paged KV cache + decode attention kernel |
| fp32, no tensor cores | ~1 TFLOP/s ceiling on FP32 cores | fp16/bf16 `mma` |
| 1 output/thread in GEMM | shared-memory-bandwidth bound | register-blocked micro-tiles + `float4` loads |
| Separate kernel per op | HBM round-trip per elementwise op | fused residual+norm, fused SwiGLU |
| Post-norm | needs LR warm-up to train | pre-norm |
| Absolute sinusoidal PE | no length extrapolation beyond training | RoPE |
| Full MHA | KV cache is `2·H·T·D` per layer | grouped-query attention |

---

## 7. References

1. A. Vaswani et al. **Attention Is All You Need.** NeurIPS 2017. arXiv:1706.03762
2. J. L. Ba, J. R. Kiros, G. E. Hinton. **Layer Normalization.** arXiv:1607.06450
3. D. Hendrycks, K. Gimpel. **Gaussian Error Linear Units (GELUs).** arXiv:1606.08415
4. M. Milakov, N. Gimelshein. **Online normalizer calculation for softmax.** arXiv:1805.02867
5. M. Harris. **Optimizing Parallel Reduction in CUDA.** NVIDIA, 2007
6. M. Harris. **CUDA Pro Tip: Write Flexible Kernels with Grid-Stride Loops.** NVIDIA Developer Blog, 2013
7. V. Volkov, J. Demmel. **Benchmarking GPUs to Tune Dense Linear Algebra.** SC'08
8. D. Kirk, W. Hwu. **Programming Massively Parallel Processors**, 3rd ed., ch. 4–5
9. G. Ruetsch, P. Micikevicius. **Optimizing Matrix Transpose in CUDA.** NVIDIA, 2009
10. T. Chan, G. Golub, R. LeVeque. **Algorithms for computing the sample variance.** The American Statistician 37(3), 1983
11. R. Xiong et al. **On Layer Normalization in the Transformer Architecture.** ICML 2020
12. T. Dao et al. **FlashAttention.** NeurIPS 2022. arXiv:2205.14135
13. NVIDIA. **CUDA C++ Programming Guide** / **CUDA C++ Best Practices Guide**
