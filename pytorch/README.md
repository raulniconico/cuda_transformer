# Modern Transformer in PyTorch (TorchScript)

The same LLaMA-style **decoder-only** Transformer as [`../modern`](../modern/),
operation for operation, written the way you would actually write it in
PyTorch — `nn.Linear`, `scaled_dot_product_attention`, `F.silu` — and then
handed to `torch.jit.script`. Same layouts, same fusion boundaries, same
dispatch decisions, same tests, same weights.

`../modern` answers "what replaced the 2017 design?". `../toolkit` answers
"what did writing the kernels by hand cost, against the CUDA libraries?".
`../modern_triton` answers "what did it cost against Triton?". This folder
answers the question anyone shipping a model actually asks first: **what if you
write no kernels at all, and let PyTorch's JIT have the graph?**

At the same seed this engine holds **bitwise identical weights** to
`../modern_triton` — same generator, same draw order — and emits **the same 32
greedy token ids**. Nothing below is a comparison between two different models.

## The short version

The library wins every kernel it has a fused implementation of, loses every
kernel it does not, and the losses are all in the same place: the ops
`../modern` fused by hand have no fused counterpart here, so the decode step
issues **122 kernel launches where `../modern` issues 43**.

| | `../modern` (CUDA C++) | `../modern_triton` | here (`jit`) | |
|---|---|---|---|---|
| GEMM 2048³, fp32 | 9.0 TFLOP/s | 6.3 | **9.6** | cuBLAS |
| GEMM 2048³, fp16 tensor cores | 27.2 TFLOP/s | 31.9 | **35.4** | |
| attention, T=1024, fp32 | 1.427 ms, 0 MB | **0.414 ms**, 0 MB | 0.300 ms, 6 MB | see below |
| attention, T=1024, fp16 | *not available* | — | **0.058 ms**, 1 MB | flash-attn-2 |
| prefill 256 tokens, fp32 | 2.696 ms | 1.670 ms | **1.346 ms** | |
| decode step, ctx=256 | **0.315 ms** | 0.767 ms | 1.040 ms | 122 launches |
| … the same step from a CUDA graph | — | 0.230 ms | **0.273 ms** | the host, removed |
| … the same step under `torch.compile` | — | — | 0.461 ms | 62 launches |
| lines of kernel/op code | 725 | 511 | **72** | `ops.py` |

Four rows are the whole story:

* **The GEMMs are free and they are the best in the repo.** `nn.Linear` is
  cuBLAS, which is what `../toolkit` spent a folder demonstrating. There is no
  tile size to choose, no `tc_shapes_ok` guard, no fallback to forget.
* **Attention is a dispatch decision, not a kernel.** `scaled_dot_product_
  attention` picks between FlashAttention-2, a memory-efficient kernel, cuDNN
  and a materialising fallback — at run time, on your dtype and your flags,
  silently. Pick right and you get a kernel nobody in this repo can match
  (0.058 ms). Pick wrong and you get 82 MB of score matrix (below).
* **Nothing else fuses.** `add_rmsnorm`, `qkv_rope_cache` and `swiglu` are one
  kernel each in `../modern`; here they are 4, ~9 and 3 ops. TorchScript's
  fuser recovers about a third of them (196 → 122 launches per decode step);
  `torch.compile` recovers most (→ 62), at 10 s of compilation.
* **So the decode step is host-bound, and worse than the folder it copies.**
  0.315 ms in CUDA C++, 1.040 ms here, 0.273 ms from a CUDA graph — the
  difference is entirely the Python interpreter issuing three times as many
  launches.

## The result this folder exists to report

`enable_gqa=True` is the one-flag version of grouped-query attention — what
`../modern`'s kernel gets for free by indexing `kv_head = head / (H / Hkv)`.
On this build, **no fused SDPA backend implements it at fp32**:

```
B=1 H=8 Hkv=2 T=1024 D=64, causal          time      peak allocation
  fp32, enable_gqa=True     -> math      1.103 ms       82.01 MB
  fp32, expand K/V first    -> mem-eff   0.300 ms        6.00 MB
  fp16, enable_gqa=True     -> flash-2   0.058 ms        1.03 MB
  ../modern_triton, fp32 flash kernel    0.414 ms        0    MB
```

The convenience flag costs **3.7× the time and 14× the memory** of expanding
K and V by hand first, because it silently falls back to the backend that
materialises the whole `[B,H,T,T]` score matrix — the thing FlashAttention
exists to avoid. It is quadratic in the context where the expansion is linear:
316 MB at T=2048, 5 GB at T=8192. Nothing warns you.

`ops.attention` therefore carries this folder's one dispatch rule: expand K/V
at fp32 prefill, keep the flag at fp16 (flash implements GQA) and at T=1
(where the score matrix is a few KB and the copy would cost more than the
attention). That rule is a *test*, not a comment — `test_ops.py` fails if the
allocation stops being sub-quadratic.

## Two more negative results

* **The KV cache is slower than recomputing at ctx=128** (1.041 ms cached vs
  0.923 ms for a full 128-token prefill: 0.9×). The cache removes arithmetic
  but not launches, and at this size the launches are the cost. The same
  comparison is **8.7×** in `../modern` and **2.1×** in `../modern_triton`; the
  number measures the host, not the cache. A KV cache is an optimisation *for
  the GPU* — whether an engine gets to keep it depends on who is issuing the
  work.
* **Ties in top-k sampling are not reproducible.** `../modern`'s kernel defines
  a total order (value descending, index ascending) and reproduces it every
  run; `torch.topk` leaves the order among equal values unspecified and returns
  a different one on CPU than on CUDA. `test_ops.py` can only assert that the
  selected *set* is a valid top-k.

## What is different from `../modern`

| `../modern` | Here | Consequence |
|---|---|---|
| `gemm.cu`: 128×128 tile, 8×8 register micro-tile, `float4` loads, WMMA path | `nn.Linear` | cuBLAS, and the best GEMM numbers in the repo |
| `tc_shapes_ok()` + silent fp32 fallback on ragged shapes | `torch.autocast` | fp16 at every shape; no fallback to forget |
| `flash_attn.cu`: 380 lines of online softmax, two parallelisations | `F.scaled_dot_product_attention` | four backends, chosen for you, at run time — see above |
| `attn_io.cu`: one kernel for QKV split + RoPE + cache write | a view, 3 slices, 2 RoPEs, 2 cache writes | ~9 launches where there was 1 |
| `norm.cu`: `add_rmsnorm`, one pass over the residual | `residual.add_()` then `rmsnorm()` | 3 passes over `B*T*d`; `torch.compile` fuses it back |
| `__sincosf` inside the RoPE kernel | a precomputed `[max_seq, D/2]` table | 128 KB of traffic instead of transcendentals |
| a `Workspace` struct: every buffer preallocated at max shape | the caching allocator | `forward` returns fresh tensors and is still graph-capturable |
| GEMM dispatch on `rows` and `use_tc` | none — cuBLAS picks, including the M=1 GEMV | but a *new* dispatch rule appears, in attention |
| `-arch=compute_90`, JIT-vs-SASS, a build | nothing to build | and nothing to autotune: it was compiled when torch was |

## Build & run

There is nothing to build.

```bash
make deps            # torch (numpy for the tests)
make test            # every op vs a float64 CPU reference, + the three modes
make run             # demo + benchmarks, torch.jit.script, fp32
make run-eager       # ... the same model with no JIT at all
make run-compile     # ... under torch.compile (inductor)
make run-tf32        # ... fp32 I/O with the matmuls on the TF32 tensor cores
make run-tc          # ... fp16 projections through torch.autocast
```

Flags: `--mode eager|jit|compile`, `--tc`, `--tf32`, `--no-bench`,
`--layers N`, `--d-model N`, `--heads N`, `--kv-heads N`.

`torch.jit.script` costs ~0.1 s and needs no cache. `torch.compile` costs ~10 s
the first time for the whole benchmark's worth of shapes, cached afterwards in
`/tmp/torchinductor_$USER`; `make distclean` drops it to time a cold start.

## Files

| File | Contents |
|---|---|
| `ops.py` | every operation, one per kernel in `../modern`, with the kernel it replaced named and what was lost |
| `model.py` | the block, the stack, the KV cache, prefill/decode, generation, and the eager/jit/compile choice |
| `main.py` | demo + benchmarks, including the SDPA backend table and the three-mode table |
| `test_ops.py` | float64 CPU references for every op, the end-to-end checks, and the mode-agreement checks |
| `TECHNICAL_REPORT.md` | full write-up: what each kernel became, the launch counts, and the measurements |

Everything in `ops.py` is written as a fully annotated free function, because
all of it has to survive `torch.jit.script`: TorchScript compiles the call
graph recursively, so one untyped helper anywhere fails the whole module. That
constraint, not style, is why there are no `*args` and no dicts of tensors.

## Model

```
h        = RMSNorm(residual) * w_attn
qkv      = h @ W_qkv^T                      (one fused GEMM for Q, K and V)
q,k      = RoPE(q), RoPE(k) ; append k, v to the cache
a        = SDPA(q, K_cache, V_cache)        (causal, grouped-query)
residual = residual + a @ W_o^T
h        = RMSNorm(residual) * w_ffn
residual = residual + (SiLU(gate) * up) @ W_down^T
...
logits   = (RMSNorm(residual) * w_final) @ E^T
```

## Measurements (RTX 5060 Laptop, sm_120, torch 2.13)

```
GEMM (cuBLAS)      fp32          TF32 TC      fp16 TC     modern fp32 / fp16
  2048^3           9.6 TFLOP/s   17.3         35.4        9.0 / 27.2
  4096^3           9.9           17.4         34.2

attention T=1024   fp32 gqa      fp32 expand  fp16 flash  modern_triton fp32
                   1.103 ms      0.300 ms     0.058 ms    0.414 ms
  scratch          82.0 MB       6.0 MB       1.0 MB      0 MB

                   eager         jit          compile     CUDA graph
prefill 256 tok    1.460 ms      1.346 ms     1.231 ms    --
decode step ctx256 1.482 ms      1.040 ms     0.461 ms    0.273 ms
kernels launched     196           122           62         (43 in ../modern)
build + warm-up    0.06 s        0.09 s       1.1 + 1.6 s

KV cache           4.0 MB (GQA, 2 KV heads) vs 16.0 MB (full MHA) -- 4x smaller
```

All 27 tests in `test_ops.py` pass against float64 CPU references (max rel err
7.6e-07 in fp32; the fp16 SDPA path matches an fp16 reference to 9.7e-04).
Three of them are end to end: the whole stack against a float64 reference
(7.1e-07), a KV-cached decode step against re-prefilling the same sequence
(3.8e-07), and `torch.jit.script` against eager — *bitwise*, since it runs the
same kernels. `torch.compile` agrees to 6.0e-07, not bitwise, because inductor
fuses the reductions differently. All three modes, and the fp16 autocast run,
emit the same 32 greedy tokens as `../modern_triton`.

## References

1. Paszke et al., *PyTorch: An Imperative Style, High-Performance Deep Learning Library*, NeurIPS 2019. arXiv:1912.01703
2. Ansel et al., *PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation*, ASPLOS 2024
3. Vaswani et al., *Attention Is All You Need*, NeurIPS 2017. arXiv:1706.03762
4. Touvron et al., *LLaMA*, arXiv:2302.13971
5. Zhang & Sennrich, *Root Mean Square Layer Normalization*, NeurIPS 2019. arXiv:1910.07467
6. Su et al., *RoFormer: Rotary Position Embedding*, arXiv:2104.09864
7. Shazeer, *GLU Variants Improve Transformer*, arXiv:2002.05202
8. Ainslie et al., *GQA*, EMNLP 2023. arXiv:2305.13245
9. Dao et al., *FlashAttention*, NeurIPS 2022. arXiv:2205.14135; *FlashAttention-2*, arXiv:2307.08691
10. Rabe & Staats, *Self-attention Does Not Need O(n²) Memory*, arXiv:2112.05682 (the memory-efficient backend)
11. Milakov & Gimelshein, *Online normalizer calculation for softmax*, arXiv:1805.02867
12. Holtzman et al., *The Curious Case of Neural Text Degeneration*, ICLR 2020
13. Micikevicius et al., *Mixed Precision Training*, ICLR 2018
