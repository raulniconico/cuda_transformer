# Transformers from scratch in CUDA

Three complete Transformer inference engines in CUDA C++. The first two are
written with **no cuBLAS, cuDNN, CUTLASS, Thrust or PyTorch** — every matrix
multiply, softmax, normalisation, activation and attention kernel is
hand-written. The third is the control experiment: the same model, built out of
the CUDA Toolkit libraries instead, to measure what the hand-written kernels
cost you.

| Folder | Model | Point |
|---|---|---|
| [`vanilla`](vanilla/) | Encoder–decoder Transformer, Vaswani et al. 2017 | the textbook formulation, kernel by kernel |
| [`modern`](modern/) | LLaMA-style decoder-only | what replaced it: RMSNorm, RoPE, GQA, SwiGLU, FlashAttention, KV cache, register-blocked GEMM, tensor cores |
| [`toolkit`](toolkit/) | the same LLaMA-style model as `modern` | the same model on **cuBLAS, CUB, cuRAND and CUDA graphs** — 1.2–2.9× faster, and one place where it is not |

Each folder is self-contained (its own `Makefile`, kernels, model, demo, tests)
and carries a `README.md` and a `TECHNICAL_REPORT.md`. Every CUDA function is
documented in the source with **how its algorithm works and where it comes
from**; the reports index all of them and give the measurements.

## Quick start

```bash
cd vanilla && make test && make run      # textbook implementation
cd ../modern && make test && make run    # modern implementation
make run-tc                              # ... with fp16 tensor cores
cd ../toolkit && make test && make run   # the same model on the CUDA Toolkit
make run-tf32                            # ... fp32 I/O on TF32 tensor cores
```

The default build emits **PTX for `compute_90`** and lets the driver JIT it, so
it runs on GPUs newer than the installed CUDA toolkit (developed on an sm_120
Blackwell part with CUDA 12.4, which cannot be targeted directly). For a known
GPU, `make ARCHFLAGS="-arch=sm_86"` builds real SASS.

All three engines use randomly initialised weights: they are complete forward
passes and generation loops, not trained models, so the token ids they emit are
meaningless by construction. Correctness is established against CPU references
instead — 13 kernel tests in `vanilla`, 18 in `modern`, 24 in `toolkit`, all
passing. `toolkit` and `modern` also agree with each other: given the same
weights they emit the same 32 greedy tokens.

## What the comparison shows

Measured on the same GPU (RTX 5060 Laptop, sm_120), same shapes:

| | vanilla | modern | toolkit |
|---|---|---|---|
| GEMM 2048³ fp32 | 0.93 TFLOP/s | 9.0 | **10.6** (18.1 on TF32) |
| GEMM 2048³ fp16 TC | — | 27.2 TFLOP/s | **36.6** |
| attention, T=1024 | 3.256 ms, 32 MB scratch | 1.427 ms, **0 MB** | **0.560 ms**, 32 MB |
| prefill 256 tokens | — | 2.696 ms | **1.230 ms** |
| decode step, ctx=256 | full recompute, 3.609 ms | KV cache, 0.315 ms | **0.203 ms** |
| KV cache size | full MHA | GQA, 4× smaller | same |

Three negative results the reports do not hide:

* `vanilla`'s *textbook* shared-memory tiled GEMM is **slower than the naive
  kernel** on this hardware (0.93 vs 1.13 TFLOP/s), because one output per
  thread makes it shared-memory-bandwidth bound while the naive kernel's reuse
  is served free by L1/L2. That is what motivates `modern`'s register-blocked
  kernel, which is 9.3× faster.
* `modern`'s FlashAttention kernel was 3.1× slower than its final form until a
  32-way shared-memory bank conflict was removed by padding the K tile stride.
* `toolkit` is only faster than `modern` **if it is linked against a cuBLAS
  that knows about the GPU**. Against the cuBLAS that shipped with the
  compiler here (12.4, JIT-ing sm_90 PTX onto an sm_120 part) the same code
  gets 3.5 TFLOP/s on fp32 — 2.6× *slower* than the hand-written kernel. "Use
  the library" is conditional advice.

And one honest cost: `toolkit`'s attention is faster because it materialises
the `T×T` score matrix and hands both products to the tensor cores. That is
32 MB at T=1024 and 2 GB at T=8192, where FlashAttention needs none — the trade
is positive at inference context lengths and negative at long ones.

## Reading order

1. `vanilla/TECHNICAL_REPORT.md` §2 — the kernel catalogue: what every CUDA
   function does and its reference.
2. `vanilla/gemm.cu`, `softmax.cu`, `attention.cu` — the three algorithms that
   carry the classical model.
3. `modern/TECHNICAL_REPORT.md` §1 — the architecture diff, with the reason for
   each change.
4. `modern/flash_attn.cu` — the online-softmax recurrence and its two
   parallelisations (prefill and decode).
5. `modern/gemm.cu` — global → shared → register blocking, and the WMMA
   tensor-core path.
6. `toolkit/TECHNICAL_REPORT.md` §2 — the same operations as library calls,
   including the row-major→column-major mapping and how grouped-query attention
   is expressed as a batched GEMM; then §3 (the attention trade), §4 (a decode
   step with no host in it) and §5 (the cuBLAS-version result).
