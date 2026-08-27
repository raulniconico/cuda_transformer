# Technical Report — The Same Transformer, on the CUDA Toolkit

**Scope.** The LLaMA-style decoder-only Transformer of `../modern`, kept
identical down to the initialisation RNG, with every dense operation moved from
a hand-written kernel to the CUDA Toolkit: cuBLAS for all matrix products, CUB
for all reductions and sorts, cuRAND for sampling, CUDA graphs for the decode
loop. The question this report answers is not "how do these kernels work?" —
`../vanilla` and `../modern` answer that — but **what the library is worth, and
where it is worth nothing.**

Hardware for all numbers: **NVIDIA GeForce RTX 5060 Laptop GPU** (sm_120,
26 SMs, 7.5 GB). Compiled by `nvcc` 12.4 to PTX for `compute_90` (the driver
JITs it), linked against **cuBLAS 13.0**, which contains native sm_120 kernels.
Section 5 shows what happens when it is linked against cuBLAS 12.4 instead, and
that turns out to be the single largest effect in this report.

---

## 1. What was replaced, and what was not

| Operation | `../modern` | Here |
|---|---|---|
| QKV / output / gate-up / down projections, LM head | register-blocked SGEMM (128×128 tile, 8×8 micro-tile) or `wmma` HGEMM | `cublasGemmEx` |
| attention `QKᵀ` and `PV`, prefill | fused into the FlashAttention kernel | `cublasGemmStridedBatchedEx` |
| attention `QKᵀ` and `PV`, decode | fused into the Flash-Decoding kernel | `cublasGemmBatchedEx` |
| block-wide sum / max | hand-written butterfly (XOR-shuffle) reduction | `cub::BlockReduce` |
| argmax over the vocabulary | hand-written block argmax | `cub::DeviceReduce::ArgMax` |
| top-k over the vocabulary | iterative k-th-largest search | `cub::DeviceRadixSort::SortPairsDescending` |
| the sampling draw | `std::mt19937` on the host, after a D2H copy | `curand_init` / `curand_uniform` (Philox) on the device |
| the decode step | ~60 kernel launches | one `cudaGraphLaunch` |

Unchanged, because no library does them better: RMSNorm and the fused
`residual += x; y = RMSNorm(residual)·w`; the fused QKV split + RoPE + KV-cache
write; SwiGLU on the concatenated gate\|up buffer; the embedding gather; the
head-merge permutation; the causal softmax. All of these move ~1 flop per byte;
they are bandwidth-bound copies with arithmetic attached, and the only thing
that matters is that they are fused and coalesced — which they already were.

The model itself — pre-norm RMSNorm, RoPE, GQA, SwiGLU, tied embeddings, no
biases — is exactly `../modern`'s, and §6 shows the two implementations produce
the same 32 greedy tokens.

---

## 2. Call catalogue

Every library call in the model, with the mapping that makes it correct.

### 2.1 `blas_linear` — the six projections and the LM head

The model stores weights in the `nn.Linear` layout: `y[rows, out] =
x[rows, in] · W[out, in]ᵀ`, all row-major. cuBLAS is column-major, and a
row-major `[M,N]` buffer is bit-identical to a column-major `[N,M]` one, so no
transpose is ever materialised — the call is issued on the transposed problem:

```
C_cm[out, rows] = opT( W_cm[in, out] ) · opN( x_cm[in, rows] )
cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N,
             out, rows, in, &alpha,
             W, in,          // lda = in
             x, in,          // ldb = in
             &beta, y, out,  // ldc = out
             compute_type, CUBLAS_GEMM_DEFAULT)
```

`compute_type` is the whole of the arithmetic-mode story:

| `Prec` | compute type | inputs | multiplies on |
|---|---|---|---|
| `FP32` | `CUBLAS_COMPUTE_32F` | fp32 | CUDA cores, IEEE fp32 |
| `TF32` | `CUBLAS_COMPUTE_32F_FAST_TF32` | fp32 | tensor cores, 10-bit mantissa, fp32 accumulate |
| `FP16` | `CUBLAS_COMPUTE_32F` with `CUDA_R_16F` operands | fp16 | tensor cores, fp32 accumulate |

TF32 is the interesting one: **fp32 in, fp32 out, no weight copy, no cast, no
change to any call site** — one enum moves every GEMM in the model onto the
tensor cores, for 1.7× over fp32 (§7). That mode does not exist for a
hand-written kernel without writing a second kernel.

### 2.2 Attention, prefill — `cublasGemmStridedBatchedEx`

```
scores[b,h,i,j] = Σ_d q[b,h,i,d] · k[b, h/(H/H_kv), j, d]
  column-major:  C[ctx, T] = opT( K[D, ctx] ) · opN( Q[D, T] )
out[b,h,i,d]    = Σ_j probs[b,h,i,j] · v[b, h/(H/H_kv), j, d]
  column-major:  C[D, T]   = opN( V[D, ctx] ) · opN( P[ctx, T] )
```

Grouped-query attention makes the query→KV-head mapping non-uniform, which a
single strided-batched call cannot express — its strides are constants. It
*can* be expressed as `B·H_kv` calls of batch size `H/H_kv` with **stride 0 on
the K/V operand**, because the query heads that share a KV head are contiguous
in memory. With `H_kv = 2` that is 2 calls per product per layer, not 8.

### 2.3 Attention, decode — `cublasGemmBatchedEx`

With one query per sequence the two products become `B·H` independent
mat-vecs of a few microseconds each, so what costs is the *number of calls*.
Measured on this model: going from 4 calls per layer (the strided form, `H_kv`
= 2) to 2 calls per layer (`H_kv` = 1) saved **45 µs per decode step** — about
20% of the whole step. The pointer-array form takes an explicit device array of
per-batch pointers, which expresses the GQA mapping exactly, so both products
collapse to **one launch each** regardless of `H_kv`.

The pointer arrays are built once at model init and never move; the score rows
are given the fixed stride `max_seq` so that the same arrays serve every
context length, which is also what lets them be baked into the decode graph
(§4).

### 2.4 CUB and cuRAND

* `cub::BlockReduce<float, 256>` in RMSNorm and in the causal softmax. CUB
  specialises the reduction at compile time for the block size *and* the
  architecture — it chooses among a raking shared-memory reduction, a
  shuffle-based one, and the `redux.sync` hardware instruction on sm_80+. The
  hand-written butterfly is locked to whichever the author picked. This is why
  the kernels here use a fixed 256-thread block with a grid-stride loop over
  the row instead of `../modern`'s block-sized-to-the-row.
* `cub::DeviceReduce::ArgMax` for greedy decoding.
* `cub::DeviceRadixSort::SortPairsDescending` over the whole vocabulary for
  top-k: with the row sorted, the top-k set is the first `k` entries, so there
  is no selection pass and no k-th-largest search at all.
* `curand_init(seed, step, 0, &state)` with Philox — counter-based, so
  "seed + step counter" gives independent streams by construction rather than
  by hope. `step` is read from **device** memory, which is what lets a replayed
  graph, whose kernel arguments are frozen, still draw a different token each
  time.

All CUB temporary storage is sized and allocated once at init: an allocation
inside a stream capture aborts the capture. So is cuBLAS's, via
`cublasSetWorkspace`.

---

## 3. The one real trade: attention

`../modern` implements FlashAttention — online softmax, score tiles kept in
registers, never written to HBM. It is the right algorithm, and this folder
deliberately does not use it, because the two matrix products it fuses are
exactly what the tensor cores are for:

```
attention prefill, B=1 H=8 D=64 causal      modern (flash)   toolkit (batched GEMM)
  T= 128                                       0.039 ms         0.095 ms
  T= 256                                       0.115 ms         0.082 ms
  T= 512                                       0.394 ms         0.161 ms
  T=1024                                       1.427 ms         0.560 ms    2.5x
  T=2048                                       5.421 ms         1.900 ms    2.9x
scratch                                        0                B·H·T² floats
```

Below `T ≈ 200` the hand-written kernel wins: the batched form is three
launches and a full round trip of the score matrix, and at that size the round
trip is all there is. From `T = 512` on, the tensor-core GEMMs dominate and the
library is 2.5–2.9× ahead.

**What it costs.** The score matrix is materialised: 32 MB at `T = 1024`,
128 MB at `T = 2048`, 512 MB at `T = 4096`, 2 GB at `T = 8192`. The time
advantage does not go away with length — both are `O(T²)` in flops — but the
memory does: on this 7.5 GB part, `T = 4096` is uncomfortable and `T = 8192` is
impossible, while FlashAttention runs both in zero scratch. **The trade is
positive for inference-length contexts and negative for long ones**, and the
correct production answer is neither of these two folders but cuDNN's
(or CUTLASS's) fused attention, which gives the tensor cores *and* the `O(T)`
memory — see §8.

The softmax in between is one block per query row, single pass, with the online
normaliser recurrence of Milakov & Gimelshein: each thread keeps a running
`(max, sum)` over its strided slice, and the two are combined across the block
with `cub::BlockReduce` (max, then sum after rescaling each partial by
`exp(m_thread − m_block)`). The masked tail is written as hard zeros rather than
skipped, because the following GEMM multiplies the full padded row.

---

## 4. The decode loop: no host in it at all

A decode step is ~60 kernels of a few microseconds each. Three things had to be
true before it could be one graph launch:

1. **No host round trip.** `../modern` copies the top-k probabilities to the
   host, draws there with `std::mt19937`, and copies the chosen id back — a
   full device synchronisation per token. Here the sort, the draw and the
   write-back are device-side (§2.4), so the step has no host dependency.

2. **No launch-time positions.** A graph freezes its kernel arguments at
   capture, so the token position cannot be an `int` argument. Every kernel
   that needs it takes a `Pos` — a host value used during prefill, a device
   pointer used by the graph — and the graph increments that counter itself
   (`advance_pos_kernel`). Same for the step counter that seeds the RNG and
   indexes the output buffer.

3. **No launch-time geometry.** Grid dimensions and GEMM extents are frozen
   too, and both depend on the context length, which grows every token. The
   context is therefore **rounded up to a 128-token bucket**: one graph is
   valid for 128 consecutive tokens, the softmax masks the padding, and the
   zero-initialised cache makes the padded columns contribute nothing. Cost: at
   most 127 wasted key columns on a mat-vec whose real cost is the cache
   traffic it reads. `max_seq = 512` therefore needs at most 4 graphs, each
   captured once, on the first step of its bucket — which doubles as the
   warm-up cuBLAS needs before a capture (its first call at a new shape both
   picks a kernel and may allocate).

The graph body is `sample(logits) → commit(ids, out[step], step++) →
forward(ids, pos) → pos++`.

**What it is worth.** Less than expected, and the reason is worth stating:

```
decode step, ctx=256          forward only   full step eager   full step in a graph
  4 layers, d_model=512         0.203 ms        0.236 ms           0.235 ms
  1 layer,  d_model=128         0.036 ms        0.045 ms           0.032 ms
```

At the default size the step is **GPU-bound**: ~60 kernels × ~3.4 µs of real
work each, against ~1.2 µs of CPU launch cost each, which the driver overlaps
with execution. The graph removes launch cost the GPU was never waiting on. On
the small model the launches dominate and the graph is **1.4× faster**. A
measured null-kernel graph on this GPU submits at 0.41 µs/kernel against
1.23 µs/kernel eagerly, so the saving is real — it is just not on the critical
path at this model size. It becomes the critical path for small models, for
CPU-contended servers, and for any step whose kernels get shorter (bigger
batch, fp8, fused kernels).

---

## 5. The result that dominates everything else: which cuBLAS

A hand-written kernel is compiled from source for the GPU in front of you. A
library is a binary that was compiled before your GPU existed, and if it has to
fall back to JIT-compiling its newest PTX, its kernel selection heuristic is
also guessing about hardware it has never seen.

```
2048^3 GEMM, sm_120                         fp32        TF32       fp16
  cuBLAS 12.4 (JIT from sm_90 PTX)        3.5 TF/s    3.6 TF/s    9.1 TF/s
  cuBLAS 13.0 (native sm_120 SASS)       10.6 TF/s   18.1 TF/s   36.6 TF/s
  ../modern, hand-written                 9.0 TF/s      --       27.2 TF/s
```

With the toolkit that shipped with the compiler, **the library loses to the
hand-written kernel by 2.6× on fp32 and 3.0× on fp16**, and TF32 buys nothing
because the JITted kernels cannot use it properly. End to end that is a 256-token
prefill of 2.334 ms instead of 1.230 ms.

So the Makefile links the newest cuBLAS it can find (`CUDA_HOME`) while
compiling with whatever `nvcc` is on `PATH` — the cuBLAS C API is stable across
major versions, so 12.4's headers drive 13.0's binary correctly; its `crt/`
headers are not, which is why only `-L` and never `-I` points at `CUDA_HOME`.
One consequence worth knowing: `cudaGetDeviceProperties` is a versioned symbol
(`..._v2`) that does not resolve across that split, so `main.cu` queries the
device through `cudaDeviceGetAttribute` instead.

---

## 6. Numerical validation

`make test` — 24 checks, all passing. What is being tested is not cuBLAS's
arithmetic but *this code's use of it*: the row-major/column-major
reinterpretation, the transpose flags, the leading dimensions, the batch
strides and the GQA pointer arrays are each silently wrong-but-plausible if
inverted.

| Check | Max relative error |
|---|---|
| `cublasGemmEx` fp32, ragged 67×130×71 | 1.9e-06 |
| … TF32 tensor cores, vs the fp32 reference | 7.2e-03 |
| … fp32 with `M = 1` (the decode mat-vec) | 6.8e-07 |
| … fp16 vs an **fp16-input** reference | 1.4e-06 |
| … fp16 vs the fp32 reference | 7.2e-03 |
| RMSNorm, fused add+RMSNorm (output and residual) | ≤ 2.2e-07 |
| SwiGLU, embedding gather, head merge, fp16 cast | ≤ 9.8e-08 |
| QKV split + RoPE + cache write, host **and** device position | ≤ 1.2e-06 |
| attention prefill (GQA, causal) vs a CPU reference | 1.0e-07 |
| softmax rows sum to 1 with a zeroed masked tail | exact |
| CUB argmax token; top-k draws inside the top-k set; draws vary with the step | exact |
| **prefill == prefill + cached decode** | 4.1e-07 |
| **graph decode == eager decode**, greedy and top-k | exact |

Note the two 7.2e-03 rows: TF32 and fp16 both carry a 10-bit mantissa, so
against an fp32 reference they differ by *input rounding alone*, identically.
Against a reference rounded the same way, the fp16 GEMM is accurate to 1.4e-06
— i.e. cuBLAS really is accumulating in fp32, as `CUBLAS_COMPUTE_32F` promises.

The strongest test is not in the table: **greedy generation matches
`../modern` token for token** — 32 argmax decisions through a 4-layer model,
identical ids from two independent implementations sharing only their weight
initialisation.

---

## 7. End-to-end measurements

RTX 5060 Laptop, sm_120, cuBLAS 13.0; `vocab=8192 d_model=512 heads=8
kv_heads=2 d_ff=1376 layers=4`.

```
GEMM 2048^3            ../modern            toolkit           gain
  fp32                 9.0  TFLOP/s         10.6 TFLOP/s      1.2x
  TF32                 --                   18.1 TFLOP/s      2.0x vs modern fp32
  fp16 tensor cores    27.2 TFLOP/s         36.6 TFLOP/s      1.3x

attention prefill
  T=1024               1.427 ms  (0 MB)     0.560 ms (32 MB)  2.5x
  T=2048               5.421 ms  (0 MB)     1.900 ms (128 MB) 2.9x

prefill, 256 tokens
  fp32                 2.696 ms   95k tok/s 1.230 ms  208k    2.2x
  TF32                 --                   0.731 ms  350k    3.7x
  fp16                 1.140 ms  225k tok/s 0.534 ms  480k    2.1x

decode step, ctx=256
  forward only         0.315 ms             0.203 ms          1.6x
  full step + sampling --                   0.235 ms
  full recompute       2.672 ms             1.217 ms

generate 32 tokens, greedy
                       10.5 ms              7.3 ms            1.4x
KV cache               4 MB (GQA, 2 KV heads) vs 16 MB (full MHA)  -- unchanged
```

Faster on every axis measured, and the prefill gain (2.2×) is larger than the
GEMM gain (1.2×) because attention improved more than the projections did.

---

## 8. What is still missing

* **Fused attention from a library.** cuDNN's scaled-dot-product-attention
  engine and CUTLASS's fused MHA give tensor-core GEMMs *and* FlashAttention's
  `O(T)` memory. Neither is installed here (this box has cuBLAS, CUB, cuRAND
  and Thrust but no cuDNN and no CUTLASS), which is why §3 is a trade rather
  than a clean win.
* **cuBLASLt with epilogues.** `cublasLtMatmul` can fuse bias, ReLU/GELU and
  the auxiliary outputs into the GEMM. SwiGLU is not one of its epilogues, so
  the fusion available here (bias, none of which this biasless model has) is
  worth nothing — but a heuristic cache via `cublasLtMatmulAlgoGetHeuristic`
  would remove cuBLAS's per-shape dispatch from the decode step.
* **fp8.** sm_120 has fp8 tensor cores and cuBLAS 13 exposes them; the weights
  would need per-tensor scales and the accumulator strategy checking.
* **Batched decode.** Everything here is batch 1 in the decode path (the
  pointer arrays are built for `B = 1`); real serving batches many sequences
  with different lengths, which is what PagedAttention exists for.
* **Graph update instead of bucketing.** `cudaGraphExecUpdate` can re-point a
  graph's kernel nodes rather than re-capturing, which would remove the 128-token
  bucket padding — but it cannot update the internals of a cuBLAS call, so it
  would mean owning the attention GEMMs again.
* **Multi-stream overlap**, weight prefetch, and everything else that matters
  only once there is more than one request in flight.

---

## 9. References

1. NVIDIA, *cuBLAS Library User Guide* — `cublasGemmEx`,
   `cublasGemmStridedBatchedEx`, `cublasGemmBatchedEx`, `cublasComputeType_t`,
   `cublasSetWorkspace`, and "CUBLAS and row-major storage".
2. NVIDIA, *CUB* — `BlockReduce` (`BLOCK_REDUCE_WARP_REDUCTIONS`),
   `DeviceReduce::ArgMax`, `DeviceRadixSort`.
3. Merrill & Garland, *Single-pass Parallel Prefix Scan with Decoupled
   Look-back*, NVIDIA Tech Report NVR-2016-002.
4. Salmon, Moraes, Dror & Shaw, *Parallel Random Numbers: As Easy as 1, 2, 3*,
   SC11 — Philox, the cuRAND generator used here.
5. Gray, *Getting Started with CUDA Graphs*, NVIDIA Developer Blog, 2019;
   NVIDIA, *CUDA C++ Programming Guide*, §"CUDA Graphs".
6. NVIDIA, *TensorFloat-32 in the A100 GPU Accelerates AI Training and HPC*.
7. Dao, Fu, Ermon, Rudra & Ré, *FlashAttention*, NeurIPS 2022,
   arXiv:2205.14135; Dao, *FlashAttention-2*, arXiv:2307.08691.
8. Milakov & Gimelshein, *Online normalizer calculation for softmax*,
   arXiv:1805.02867.
9. Kwon et al., *Efficient Memory Management for LLM Serving with
   PagedAttention*, SOSP 2023.
10. Touvron et al., *LLaMA*, arXiv:2302.13971; Zhang & Sennrich, *RMSNorm*,
    NeurIPS 2019, arXiv:1910.07467; Su et al., *RoFormer*, arXiv:2104.09864;
    Ainslie et al., *GQA*, EMNLP 2023, arXiv:2305.13245; Shazeer, *GLU Variants
    Improve Transformer*, arXiv:2002.05202.
11. Luitjens, *CUDA Pro Tip: Increase Performance with Vectorized Memory
    Access*, NVIDIA Developer Blog, 2013.
