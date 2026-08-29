# Transformers from scratch in CUDA

Four complete Transformer inference engines. The first two are written in CUDA
C++ with **no cuBLAS, cuDNN, CUTLASS, Thrust or PyTorch** — every matrix
multiply, softmax, normalisation, activation and attention kernel is
hand-written. The third is the control experiment: the same model, built out of
the CUDA Toolkit libraries instead, to measure what the hand-written kernels
cost you. The fourth is the other control: the same model again, with every
kernel rewritten in **Triton**, to measure what writing them by hand cost you.

| Folder | Model | Point |
|---|---|---|
| [`vanilla`](vanilla/) | Encoder–decoder Transformer, Vaswani et al. 2017 | the textbook formulation, kernel by kernel |
| [`modern`](modern/) | LLaMA-style decoder-only | what replaced it: RMSNorm, RoPE, GQA, SwiGLU, FlashAttention, KV cache, register-blocked GEMM, tensor cores |
| [`toolkit`](toolkit/) | the same LLaMA-style model as `modern` | the same model on **cuBLAS, CUB, cuRAND and CUDA graphs** — 1.2–2.9× faster, and one place where it is not |
| [`modern_triton`](modern_triton/) | the same LLaMA-style model as `modern` | the same model in **Triton** — 3.4× faster attention, 1.4× slower fp32 GEMM, and a new bottleneck that is not the GPU |

Each folder is self-contained (its own `Makefile`, kernels, model, demo, tests)
and carries a `README.md` and a `TECHNICAL_REPORT.md`. Every kernel is
documented in the source with **how its algorithm works and where it comes
from**; the reports index all of them and give the measurements.

## Quick start

```bash
cd vanilla && make test && make run      # textbook implementation
cd ../modern && make test && make run    # modern implementation
make run-tc                              # ... with fp16 tensor cores
cd ../toolkit && make test && make run   # the same model on the CUDA Toolkit
make run-tf32                            # ... fp32 I/O on TF32 tensor cores
cd ../modern_triton && make deps         # the same model in Triton (needs torch)
make test && make run                    # ... fp32; also run-tf32 and run-tc
```

The default build emits **PTX for `compute_90`** and lets the driver JIT it, so
it runs on GPUs newer than the installed CUDA toolkit (developed on an sm_120
Blackwell part with CUDA 12.4, which cannot be targeted directly). For a known
GPU, `make ARCHFLAGS="-arch=sm_86"` builds real SASS.

`modern_triton` is the exception to that build note: Triton compiles for the
GPU that is actually present, so there are no ARCH flags at all — at the cost
of ~14 s of autotuning per process and a recompile at every new shape.

All four engines use randomly initialised weights: they are complete forward
passes and generation loops, not trained models, so the token ids they emit are
meaningless by construction. Correctness is established against CPU references
instead — 13 kernel tests in `vanilla`, 18 in `modern`, 24 in `toolkit`, 25 in
`modern_triton`, all passing. `toolkit` and `modern` also agree with each
other: given the same weights they emit the same 32 greedy tokens.

## What the comparison shows

Measured on the same GPU (RTX 5060 Laptop, sm_120), same shapes:

| | vanilla | modern | toolkit | modern_triton |
|---|---|---|---|---|
| GEMM 2048³ fp32 | 0.93 TFLOP/s | 9.0 | **10.6** (18.1 on TF32) | 6.3 (16.2 on TF32) |
| GEMM 2048³ fp16 TC | — | 27.2 TFLOP/s | **36.6** | 31.9 |
| attention, T=1024 | 3.256 ms, 32 MB scratch | 1.427 ms, **0 MB** | 0.560 ms, 32 MB | **0.414 ms**, **0 MB** (0.105 on TF32) |
| prefill 256 tokens | — | 2.696 ms | 1.230 ms | 1.670 ms (**0.846** on TF32) |
| decode step, ctx=256 | full recompute, 3.609 ms | KV cache, 0.315 ms | **0.203 ms** | 0.767 ms (0.230 from a CUDA graph) |
| KV cache size | full MHA | GQA, 4× smaller | same | same |

Five negative results the reports do not hide:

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
* `modern_triton`'s **strict-fp32 GEMM is 1.4× slower** than the hand-written
  register-blocked kernel (6.3 vs 9.0 TFLOP/s): `tl.dot` at `input_precision=
  "ieee"` does not reproduce what 64 accumulator registers per thread and a
  hand-chosen 8×8 outer product get out of the FMA pipe. At every other
  precision the ordering reverses.
* `modern_triton`'s decode step is **70% host launch overhead** — 0.230 ms of
  GPU work issued in 0.767 ms, because 43 kernel launches per token go through
  the Python interpreter. Adding autotuning to the GEMV kernel nearly halved
  the GPU time and made the *engine* 24% slower, because the autotuner's cache
  lookup runs on every launch. Fast kernels are not a fast engine.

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
7. `modern_triton/flash_attn.py` next to `modern/flash_attn.cu` — the same
   online-softmax recurrence, with two `tl.dot`s where there were two
   hand-mapped scalar loops, and the bank-conflict fix that is now
   inexpressible. Then `modern_triton/TECHNICAL_REPORT.md` §3 (why that is
   3.4× faster), §2 (the one place it loses), and §5 (the host).
