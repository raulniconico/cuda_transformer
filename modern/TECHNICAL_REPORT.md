# Technical Report — A Modern Transformer in Pure CUDA

**Scope.** A from-scratch CUDA C++ implementation of a LLaMA-style
decoder-only Transformer, with no BLAS/DNN library of any kind, incorporating
the architectural and systems techniques that superseded the 2017 design. The
companion report in `../vanilla` implements *Attention Is All You Need*
verbatim; this one states what changed, why, how each kernel works, and what
each change is worth in measured time and memory on the same GPU.

Hardware for all numbers: **NVIDIA GeForce RTX 5060 Laptop GPU** (sm_120,
26 SMs, 7.5 GB), CUDA 12.4, PTX JIT from `compute_90`, fp32 unless stated.

---

## 1. Architecture

### 1.1 The block

```
h        = RMSNorm(residual) ⊙ w_attn                        [pre-norm]
qkv      = h W_qkvᵀ                                          [one fused GEMM]
q, k, v  = split(qkv);  q ← RoPE(q, pos);  k ← RoPE(k, pos)  [fused]
K, V     ← append k, v to the KV cache at `pos`              [fused]
a        = FlashAttention(q, K, V)     causal, grouped-query
residual = residual + a W_oᵀ
h        = RMSNorm(residual) ⊙ w_ffn                         [fused with the add]
residual = residual + ( SiLU(h W_gateᵀ) ⊙ (h W_upᵀ) ) W_downᵀ
```

and after the last layer `logits = (RMSNorm(residual) ⊙ w_final) Eᵀ`.

Every departure from 2017, and why:

| Change | Reason | Source |
|---|---|---|
| **Pre-norm** instead of post-norm | leaves an unobstructed identity path from embeddings to output; removes the need for learning-rate warm-up in deep stacks | Xiong et al., ICML 2020 |
| **RMSNorm** instead of LayerNorm | re-centring contributes ~nothing; dropping it removes one reduction pass and one parameter tensor | Zhang & Sennrich 2019 |
| **RoPE** instead of additive sinusoidal PE | position enters the dot product as a pure *relative* offset; extrapolates; nothing is added to the residual stream | Su et al. 2021 |
| **SwiGLU** instead of ReLU FFN | best of the GLU variants at matched parameter count (width shrinks to ≈ 8d/3) | Shazeer 2020 |
| **GQA** instead of full MHA | KV cache shrinks by `H/H_kv`; decode is cache-bandwidth-bound, so this is a direct speedup | Ainslie et al. 2023 |
| **Decoder-only** | one stack, one objective; cross-attention disappears | Radford et al. 2018/2019 |
| **No biases anywhere** | they cost parameters and a kernel and measurably do nothing at scale | LLaMA / PaLM practice |
| **Tied embedding / LM head** | kept from 2017 | Vaswani §3.4; Press & Wolf 2017 |

### 1.2 Systems techniques

| Technique | What it removes | Measured here |
|---|---|---|
| FlashAttention (online softmax) | the `T×T` score tensor and 4 HBM passes over it | 32 MB → 0 at `T=1024`; 3.256 → 1.482 ms |
| KV cache + dedicated decode kernel | re-running the prefix every step | 3.609 → 0.315 ms per token at ctx 256 |
| Register-blocked GEMM | shared-memory bandwidth as the GEMM bottleneck | 0.93 → 8.6 TFLOP/s |
| fp16 tensor cores (`wmma`) | fp32 CUDA-core throughput as the ceiling | 8.6 → 27.2 TFLOP/s |
| Fused QKV / gate+up GEMMs | 2 extra reads of the activation, 3 extra launches | folded into the numbers above |
| Fused residual-add + RMSNorm | one HBM round trip per sublayer | ditto |
| Fused QKV-split + RoPE + cache write | two HBM round trips of the QKV tensor | ditto |
| On-device top-k sampling | copying a whole logit row to the host per token | 2k floats instead of `vocab` |

---

## 2. Kernel catalogue

Every kernel is documented at its definition; this is the index.

| Kernel | File | Algorithm | Reference |
|---|---|---|---|
| `warp_reduce_sum/max`, `block_reduce` | `common.cuh` | butterfly shuffle reduction; two-stage block reduction | Harris 2007 |
| `ldg4` | `common.cuh` | bounds- **and alignment**-guarded 128-bit load, scalar tail | Luitjens 2013 |
| `sgemm_rt_kernel<TRANS_B>` | `gemm.cu` | 128×128 block tile, 8×8 register micro-tile, `float4` I/O, A staged transposed | Volkov & Demmel 2008; CUTLASS; Boehm 2022 |
| `gemv_kernel` | `gemm.cu` | one block per output element, `float4` strided K-walk + block reduction | CUDA Best Practices |
| `hgemm_tc_kernel` | `gemm.cu` | `wmma` m16n16k16, 4 warps × 32×32 quadrant, fp16 in / fp32 accumulate, `col_major` B fragment reads the `[N,K]` weight with no transpose | CUDA Prog. Guide (WMMA); Markidis et al. 2018 |
| `cast_to_half_kernel` | `gemm.cu` | grid-stride fp32→fp16 narrowing | Micikevicius et al. 2018 |
| `rmsnorm_kernel<FUSE_RESIDUAL>` | `norm.cu` | one block per row, `float4` sum-of-squares, one block reduction; optional fused residual add | Zhang & Sennrich 2019; vLLM |
| `qkv_rope_cache_kernel` | `attn_io.cu` | one thread per rotation pair; splits fused QKV, rotates Q/K, writes K/V into the cache | Su et al. 2021; Ainslie et al. 2023 |
| `flash_prefill_kernel<WARPS,BC>` | `flash_attn.cu` | one warp per query row, block-shared K/V tiles, online softmax, lane-per-key scoring then lane-per-dimension accumulation | Dao et al. 2022/2023 |
| `flash_decode_kernel<WARPS>` | `flash_attn.cu` | keys split across warps, per-warp online softmax, exact cross-warp rescaling merge | Flash-Decoding 2023 |
| `swiglu_kernel` | `swiglu.cu` | elementwise `SiLU(gate)*up` over a fused `[gate|up]` buffer, `float4` | Shazeer 2020; Elfwing et al. 2018 |
| `embedding_kernel` | `embed.cu` | coalesced `float4` gather, no scaling | Touvron et al. 2023 |
| `merge_heads_kernel` | `embed.cu` | `[B,H,T,D] → [B,T,HD]`, D-major so both sides are coalesced | Ruetsch & Micikevicius 2009 |
| `argmax_rows_kernel` | `sampling.cu` | block reduction over (value, index) pairs | Harris 2007 |
| `topk_softmax_kernel` | `sampling.cu` | k rounds of *thresholded* block arg-max (selection, not sorting) + renormalised temperature softmax | Fan et al. 2018; Holtzman et al. 2020 |

---

## 3. The algorithms that carry the work

### 3.1 Register-blocked GEMM — fixing `../vanilla`'s negative result

The vanilla report measured its textbook shared-memory GEMM at **0.93
TFLOP/s**, *slower* than the naive kernel (1.13 TFLOP/s). The diagnosis: with
one output element per thread, the inner loop issues two shared-memory loads
per FMA, so the kernel is limited by shared-memory bandwidth while the naive
kernel's reuse is served for free by L1/L2.

The fix is a second level of blocking:

```
global memory --(128x8, 8x128 tiles)--> shared memory
shared memory --(8-element slivers)---> registers
registers     --(8x8 outer product)---> 64 accumulators
```

* 256 threads/block, one block per 128×128 output tile, one thread per 8×8
  micro-tile;
* per k-step a thread reads 8+8 values from shared memory and does **64 FMAs**
  → 0.25 shared loads per FMA, an 8× reduction over the vanilla kernel;
* tile geometry chosen so 256 threads × `float4` = 1024 = `BM*BK` = `BN*BK`
  exactly — every thread issues exactly one 128-bit load per operand per step;
* **A is staged transposed** (`As[BK][BM]`) so the column the inner loop needs
  becomes contiguous and is read as two `float4`s, bank-conflict-free; the
  transpose rides along on a shared-memory store that had to happen anyway;
* edge tiles are predicated and zero-filled, and the vector load is taken only
  when the quad is in range *and* 16-byte aligned (`ldg4`) — so ragged shapes
  are correct without a separate clean-up kernel. This mattered in practice: a
  `K=71` matrix has rows that are not 16-byte aligned, and an unguarded
  `float4` load there faults with `misaligned address`.

| N (N³) | vanilla tiled | this kernel | fp16 tensor cores |
|---|---|---|---|
| 512 | — | 0.074 ms / 3.6 TF | 0.017 ms / 16.2 TF |
| 1024 | 2.369 ms / 0.91 TF | 0.322 ms / 6.7 TF | 0.093 ms / 23.0 TF |
| 2048 | 18.57 ms / 0.93 TF | 1.999 ms / 8.6 TF | 0.632 ms / 27.2 TF |
| 4096 | 157.4 ms / 0.87 TF | 17.57 ms / 7.8 TF | 6.186 ms / 22.2 TF |

**9.3× from register blocking, a further 3.2× from tensor cores, 29× total.**

**Tensor cores.** `hgemm_tc_kernel` uses the WMMA API: one `mma_sync` issues a
warp-wide 16×16×16 multiply-accumulate (8192 flops in one instruction). A block
of 4 warps computes a 64×64 tile as a 2×2 grid of accumulator fragments per
warp. Inputs are fp16, accumulation is fp32 — the standard mixed-precision
recipe, and the reason the measured error is the fp16 *input* rounding
(1.2e-02 relative against an fp32 reference, but 5.4e-06 against a reference
computed from fp16-rounded inputs) and does not grow with K. Because a
`matrix_b` fragment in `col_major` order reads element `(k,n)` at
`ptr[k + n·ldm]`, the `[N,K]` weight layout is consumed directly with no
transpose kernel.

**Decode GEMV.** At `M = 1` the 128×128 tiling wastes 99% of its accumulators,
and the operation is pure weight streaming (2 flops per 4 bytes). A separate
kernel — one block per output element, `float4` walk down `K`, block reduction
— is dispatched for `M ≤ 8`.

### 3.2 FlashAttention

The recurrence, for one query row, after `i` key tiles:

```
m_i = running max of scores      l_i = running Σ exp(score − m_i)
o_i = running Σ exp(score − m_i)·v        (unnormalised)

on a new tile:   m' = max(m_i, tile max)
                 α  = exp(m_i − m')
                 l  = α·l_i + Σ_j exp(s_j − m')
                 o  = α·o_i + Σ_j exp(s_j − m')·v_j
answer = o_T / l_T
```

Exact, not approximate: it is the shift-invariance of softmax applied
incrementally. `S` is never written, so attention memory drops from `O(T²)` to
`O(T)` and HBM traffic from `O(T²)` to `O(T·D)`.

**Prefill kernel — parallel decomposition** (FlashAttention-2 loop order:
queries outer, keys inner):

* grid `(⌈T/4⌉, B·H)`, block = 4 warps, **one warp owns one query row**;
* the whole block cooperatively stages a `BC=32`-key tile of K and V into
  shared memory — reused by all 4 queries in the block;
* scoring: **lane j scores key j**, reading the query from shared memory
  (a broadcast) and the key row from the shared tile; the tile max and sum are
  single warp-shuffle reductions, which is why one-warp-per-query is the
  natural mapping;
* accumulation flips the parallelism: **lane i owns head dimensions
  i, i+32, …**, so the `Vs[j][d]` reads are stride-1 across lanes and each
  lane's accumulator lives in registers for the whole kernel;
* causal masking is two-level — whole tiles past the block's last query are
  never loaded, and individual keys are masked inside the final tile.

**A bank conflict worth 3.1×.** The first working version stored the K tile
with row stride `D`. In the scoring loop lane `j` reads `Ks[j·D + d]`; with
`D = 64` (a multiple of 32) *every lane maps to the same shared-memory bank*, a
32-way conflict that serialised the hottest loop. Padding the row stride to
`D+1` shifts each row by one bank and makes the access conflict-free:

| T | before padding | after |
|---|---|---|
| 512 | 1.221 ms | 0.396 ms |
| 1024 | 4.616 ms | 1.482 ms |
| 2048 | 17.984 ms | 5.585 ms |

V is deliberately *not* padded — its loop already runs lanes along `d`, which
is stride-1. This is the kind of defect that is invisible to a correctness
test and costs 3× in production; it is why the report quotes both numbers.

**Against the vanilla path** (B=1, H=8, D=64, causal):

| T | vanilla unfused | flash | scratch: vanilla → flash |
|---|---|---|---|
| 128 | 0.052 ms | 0.039 ms | 0.5 MB → 0 |
| 256 | 0.182 ms | 0.117 ms | 2 MB → 0 |
| 512 | 0.766 ms | 0.396 ms | 8 MB → 0 |
| 1024 | 3.256 ms | 1.482 ms | 32 MB → 0 |
| 2048 | — | 5.585 ms | 128 MB → 0 |

2.2× faster at `T=1024` **and** the `O(T²)` term disappears from the memory
budget entirely. Both still scale as `T²` in *time* (attention is quadratic in
compute; only the memory traffic is fixed), and this kernel remains fp32 on
CUDA cores — a production kernel would run the two inner products on tensor
cores, which is the largest remaining gap.

**Decode kernel (Flash-Decoding).** One query against the whole cache: the
prefill kernel would leave 31/32 of a warp idle, and the operation is a pure
streaming read of the cache. So the *keys* are split across warps — warp `w`
takes keys `w, w+8, w+16, …` and runs its own online-softmax recurrence — and
the 8 partial states are merged at the end with the same rescaling identity
that combines two tiles inside a warp:

```
M = max_w m_w      l = Σ_w e^(m_w − M) l_w      o = Σ_w e^(m_w − M) o_w / l
```

Exact, not an approximation. Within a warp the parallelism is over the head
dimension (lane `i` owns dims `i, i+32, …`), so both the K row and the V row
are read fully coalesced. Without this split a single warp would walk thousands
of keys serially and decode would be latency-bound at long context.

### 3.3 Fused QKV split + RoPE + KV-cache write

RoPE rotates each 2-D feature pair of q and k by an angle proportional to
absolute position:

```
θ_p = pos · base^(−2p/D)
[x_p, x_{p+D/2}] ← [x_p cos θ_p − x_{p+D/2} sin θ_p ,
                    x_{p+D/2} cos θ_p + x_p sin θ_p]
```

so that `⟨R_m q, R_n k⟩` depends on `m` and `n` only through `m − n` — position
enters attention as a pure relative offset, with no position tensor and no
additive term, and the context can be stretched by changing `base` alone
(NTK/YaRN scaling). This implementation uses the rotate-half pairing
(`p` with `p + D/2`) of LLaMA/HuggingFace rather than the adjacent-pair
convention of the original paper; the two are related by a fixed permutation of
the head dimension and are equivalent as long as q and k agree.

One kernel does three jobs — split the fused `[B,T,(H+2H_kv)·D]` QKV buffer,
rotate Q and K (not V), and write K/V straight into the cache at their absolute
positions — saving two full HBM round trips of the QKV tensor and two launches.
One thread per rotation pair means each thread reads exactly the two elements
it rotates and writes them to their destination; `__sincosf` computes the angle
on the fly, which is cheaper than the table load it replaces.

GQA appears here as nothing more than a head-slot layout: `H` query heads,
`H_kv` key/value heads, and the query→KV head mapping `h/(H/H_kv)` lives in the
attention kernel. The KV cache shrinks by `H/H_kv` (4× at the default config:
4.0 MB instead of 16.0 MB), and since several query heads read the same cache
rows they hit in L2 rather than costing extra DRAM.

### 3.4 Fused residual-add + RMSNorm

```
residual ← residual + x
y        ← RMSNorm(residual) ⊙ w
```

Every block does exactly this twice. Unfused it is two launches and two passes
of the hidden state through HBM; fused, the row is read once and stays hot in
L1 between the sum-of-squares reduction and the rescale. RMSNorm itself needs
only **one** block reduction where LayerNorm needs two, since there is no mean
to subtract. The kernel is templated on the fusion so that the very first
norm of the stack (which has no residual to add) shares the same code.

The stack is wired so this is the *only* norm kernel used: layer `ℓ`'s FFN
output is added and normalised with layer `ℓ+1`'s attention gain — and the last
layer uses the final norm's gain — so `2L` add-and-norm pairs cost `2L`
launches instead of `4L`.

### 3.5 Top-k sampling without a sort

Greedy decoding is degenerate; real decoders truncate the distribution and
sample. The kernel extracts the k largest logits with **k rounds of thresholded
block arg-max**: round `r` finds the largest (value, index) pair strictly below
round `r−1`'s winner in the total order (value desc, index asc). Carrying the
previous winner as a threshold makes each round an ordinary parallel reduction
with one extra predicate — nothing is marked, compacted or sorted, and repeated
logit values are handled correctly because the index is part of the order.
Cost is `O(k·cols/threads)`, far below any full sort for `k ≤ 64` and a vocab
in the tens of thousands. The k survivors are softmaxed among themselves with
temperature, and only `2k` numbers cross the PCIe bus per token instead of a
whole vocabulary row.

---

## 4. Numerical validation

`test_kernels.cu` checks all 18 kernels against independent CPU references
(GEMM and attention references accumulate in `double`), deliberately using
awkward shapes — `M=67, N=130, K=71`; `T=70` with `T_max=96`; `d_ff=300`;
`pos0=3` — so ragged tiles, partial warps, cache offsets and multi-pass tails
are all exercised.

```
sgemm register-tiled (ragged)    max rel err = 1.795e-06   PASS
sgemm (aligned float4 path)      max rel err = 7.364e-06   PASS
gemv (decode path)               max rel err = 1.051e-06   PASS
hgemm tensor cores (vs fp16 ref) max rel err = 5.435e-06   PASS
  ^ same kernel vs fp32 ref      max rel err = 1.233e-02   (fp16 input rounding)
rmsnorm                          max rel err = 1.448e-07   PASS
add_rmsnorm (residual out)       max rel err = 0.000e+00   PASS
add_rmsnorm (normed out)         max rel err = 1.565e-07   PASS
swiglu (fused gate*up)           max rel err = 9.813e-08   PASS
qkv split + RoPE (q)             max rel err = 1.150e-06   PASS
qkv split + RoPE -> k cache      max rel err = 8.583e-07   PASS
qkv split -> v cache             max rel err = 0.000e+00   PASS
flash prefill (causal, GQA)      max rel err = 5.115e-07   PASS
flash decode (split-K merge)     max rel err = 1.145e-07   PASS
embedding gather                 max rel err = 0.000e+00   PASS
merge_heads                      max rel err = 0.000e+00   PASS
argmax_rows                                                PASS
topk_softmax (k=8)                                         PASS
```

Two results deserve comment. **FlashAttention is not an approximation**: the
prefill kernel matches an exact CPU attention (materialised scores, three-pass
softmax, `double` accumulation) to 5.1e-07, and the decode kernel — whose
answer is assembled from 8 independently-rescaled partial softmaxes — to
1.1e-07. **The tensor-core kernel's 1.2e-02** gap against the fp32 reference is
entirely the fp16 representation error of its inputs: against a reference built
from fp16-rounded inputs it agrees to 5.4e-06, confirming the fp32 accumulator
is doing its job and the error does not grow with `K`.

---

## 5. End-to-end behaviour

Default config: `vocab=8192, d_model=512, H=8, H_kv=2, d_ff=1376, layers=4,
max_seq=512`.

| | fp32 | fp16 tensor cores |
|---|---|---|
| prefill, 256 tokens | 3.683 ms (69.5k tok/s) | 1.127 ms (227k tok/s) |
| greedy decode | 0.33 ms/token | 0.35 ms/token |

The decode path does not speed up under `--tc`, and should not: at `M = 1`
every projection dispatches to the GEMV kernel, which is bandwidth-bound on
weight streaming — halving the arithmetic precision does not move a kernel that
is waiting on DRAM. (Storing the *weights* in fp16 would halve that traffic and
is the real decode-side win; this implementation keeps fp32 weights so that the
fp32 and tensor-core paths are directly comparable.)

| decode step | cached | full recompute | speedup |
|---|---|---|---|
| ctx = 128 | 0.288 ms | 2.491 ms | 8.7× |
| ctx = 256 | 0.315 ms | 3.609 ms | 11.5× |

The gap widens with context, as it must: recompute is `O(t²)` per step, cached
decode is `O(t)`, and the crossover has already happened by `t = 128`.

Generated ids are meaningless (random weights), but the sampler is visibly
doing its job: greedy emits a fixed sequence, top-k=40 at T=0.8 emits a
different one from the same prompt.

---

## 6. What is still missing

Honest gaps against a production engine, none of which are hidden by the
numbers above:

| Missing | Cost |
|---|---|
| Attention inner products on tensor cores | the prefill kernel is fp32 CUDA-core bound; ~2–3× left on the table |
| fp16/int8 **weight** storage | decode is weight-bandwidth-bound; fp16 weights would nearly halve step time |
| Paged KV cache (vLLM-style block tables) | the cache here is a dense `[B,H_kv,max_seq,D]` slab, so batch memory is sized for the worst case |
| Continuous batching | one request at a time; the GPU is idle between decode steps |
| `cp.async` / double-buffered GEMM tiles | ~15–20% left in the SGEMM: loads are not overlapped with math |
| Speculative decoding, quantisation, CUDA graphs | orthogonal, all standard now |
| Training (backward pass) | this is an inference engine; no autograd, no optimiser |

---

## 7. References

1. A. Vaswani et al. **Attention Is All You Need.** NeurIPS 2017. arXiv:1706.03762
2. H. Touvron et al. **LLaMA: Open and Efficient Foundation Language Models.** arXiv:2302.13971
3. B. Zhang, R. Sennrich. **Root Mean Square Layer Normalization.** NeurIPS 2019. arXiv:1910.07467
4. J. Su et al. **RoFormer: Enhanced Transformer with Rotary Position Embedding.** arXiv:2104.09864
5. N. Shazeer. **GLU Variants Improve Transformer.** arXiv:2002.05202
6. N. Shazeer. **Fast Transformer Decoding: One Write-Head is All You Need.** arXiv:1911.02150
7. J. Ainslie et al. **GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints.** EMNLP 2023. arXiv:2305.13245
8. T. Dao et al. **FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness.** NeurIPS 2022. arXiv:2205.14135
9. T. Dao. **FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning.** arXiv:2307.08691
10. T. Dao et al. **Flash-Decoding for long-context inference.** Stanford CRFM blog, 2023
11. M. Milakov, N. Gimelshein. **Online normalizer calculation for softmax.** arXiv:1805.02867
12. M. Rabe, C. Staats. **Self-attention Does Not Need O(n²) Memory.** arXiv:2112.05682
13. R. Xiong et al. **On Layer Normalization in the Transformer Architecture.** ICML 2020
14. W. Kwon et al. **Efficient Memory Management for LLM Serving with PagedAttention.** SOSP 2023
15. S. Elfwing et al. **Sigmoid-Weighted Linear Units for Neural Network Function Approximation.** Neural Networks, 2018
16. A. Fan, M. Lewis, Y. Dauphin. **Hierarchical Neural Story Generation.** ACL 2018
17. A. Holtzman et al. **The Curious Case of Neural Text Degeneration.** ICLR 2020
18. P. Micikevicius et al. **Mixed Precision Training.** ICLR 2018
19. S. Markidis et al. **NVIDIA Tensor Core Programmability, Performance & Precision.** IPDPSW 2018
20. V. Volkov, J. Demmel. **Benchmarking GPUs to Tune Dense Linear Algebra.** SC'08
21. NVIDIA. **CUTLASS: Efficient GEMM in CUDA**; **CUDA C++ Programming Guide** (WMMA, shared memory); **CUDA C++ Best Practices Guide**
22. J. Luitjens. **CUDA Pro Tip: Increase Performance with Vectorized Memory Access.** NVIDIA Developer Blog, 2013
23. M. Harris. **Optimizing Parallel Reduction in CUDA.** NVIDIA, 2007
24. S. Boehm. **How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance.** 2022
