# Transformers from scratch in CUDA

Five complete Transformer inference engines. The first two are written in CUDA
C++ with **no cuBLAS, cuDNN, CUTLASS, Thrust or PyTorch** — every matrix
multiply, softmax, normalisation, activation and attention kernel is
hand-written. The other three are the controls, each measuring what the
hand-written kernels bought or cost: the same model on the CUDA Toolkit
libraries, the same model with every kernel rewritten in **Triton**, and the
same model with no kernels at all — idiomatic **PyTorch**, JIT-compiled.

| Folder | Model | Point |
|---|---|---|
| [`vanilla`](vanilla/) | Encoder–decoder Transformer, Vaswani et al. 2017 | the textbook formulation, kernel by kernel |
| [`modern`](modern/) | LLaMA-style decoder-only | what replaced it: RMSNorm, RoPE, GQA, SwiGLU, FlashAttention, KV cache, register-blocked GEMM, tensor cores |
| [`toolkit`](toolkit/) | the same LLaMA-style model as `modern` | the same model on **cuBLAS, CUB, cuRAND and CUDA graphs** — 1.2–2.9× faster, and one place where it is not |
| [`modern_triton`](modern_triton/) | the same LLaMA-style model as `modern` | the same model in **Triton** — 3.4× faster attention, 1.4× slower fp32 GEMM, and a new bottleneck that is not the GPU |
| [`pytorch`](modern_pytorch/) | the same LLaMA-style model as `modern` | the same model in **PyTorch + `torch.jit.script`** — 72 lines of ops, the fastest attention in the repo, and 122 kernel launches where CUDA needs 43 |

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
cd ../pytorch && make test && make run   # the same model in PyTorch (TorchScript)
make run-compile                         # ... under torch.compile; also run-eager
```

The default build emits **PTX for `compute_90`** and lets the driver JIT it, so
it runs on GPUs newer than the installed CUDA toolkit (developed on an sm_120
Blackwell part with CUDA 12.4, which cannot be targeted directly). For a known
GPU, `make ARCHFLAGS="-arch=sm_86"` builds real SASS.

`modern_triton` and `pytorch` are the exceptions to that build note. Triton
compiles for the GPU that is actually present, so there are no ARCH flags at
all — at the cost of ~14 s of autotuning per process and a recompile at every
new shape. `pytorch` has nothing to compile at all unless you ask for
`torch.compile`, which costs ~10 s once and is then cached.

All five engines use randomly initialised weights: they are complete forward
passes and generation loops, not trained models, so the token ids they emit are
meaningless by construction. Correctness is established against CPU references
instead — 13 kernel tests in `vanilla`, 18 in `modern`, 24 in `toolkit`, 25 in
`modern_triton`, 27 in `pytorch`, all passing. The engines also agree with each
other: given the same weights, `modern` and `toolkit` emit the same 32 greedy
tokens, and `modern_triton` and `pytorch` — which draw *bitwise identical*
weights from the same generator — emit the same 32 as each other, in every
precision and every execution mode.

## What the comparison shows

Measured on the same GPU (RTX 5060 Laptop, sm_120), same shapes:

| | vanilla | modern | toolkit | modern_triton | pytorch |
|---|---|---|---|---|---|
| GEMM 2048³ fp32 | 0.93 TFLOP/s | 9.0 | **10.6** (18.1 on TF32) | 6.3 (16.2 on TF32) | 9.6 (17.3 on TF32) |
| GEMM 2048³ fp16 TC | — | 27.2 TFLOP/s | **36.6** | 31.9 | 35.4 |
| attention, T=1024 | 3.256 ms, 32 MB scratch | 1.427 ms, **0 MB** | 0.560 ms, 32 MB | 0.414 ms, **0 MB** (0.105 on TF32) | 0.300 ms, 6 MB (**0.058** on fp16) |
| prefill 256 tokens | — | 2.696 ms | 1.230 ms | 1.670 ms (0.846 on TF32) | 1.346 ms (**1.231** compiled) |
| decode step, ctx=256 | full recompute, 3.609 ms | KV cache, 0.315 ms | **0.203 ms** | 0.767 ms (0.230 from a CUDA graph) | 1.040 ms (0.461 compiled) |
| kernels per decode step | — | 43 | ~60, or **one graph launch** | 43 | 122 (62 compiled) |
| lines of kernel code | 357 | 725 | 555 | 511 | **72** |
| KV cache size | full MHA | GQA, 4× smaller | same | same | same |

Seven negative results the reports do not hide:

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
* `pytorch`'s attention is the fastest in the repo and the most expensive, from
  the same call. `scaled_dot_product_attention` picks its backend at run time,
  and **no fused backend implements `enable_gqa=True` at fp32**: the convenient
  flag falls back to the kernel that materialises the score matrix — 82 MB and
  1.103 ms at T=1024, against 6 MB and 0.300 ms for expanding K and V by hand
  first. Nothing warns you. At fp16 the same call is FlashAttention-2, 0.058 ms.
* `pytorch`'s **KV cache is slower than recomputing** at ctx=128 (1.041 vs
  0.923 ms). The same comparison is 8.7× in `modern` and 2.1× in
  `modern_triton`. The cache removes arithmetic, not launches, and at 122
  launches per token the launches are the cost — so the number measures the
  host, not the cache.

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
8. `modern_pytorch/ops.py` — all fifteen of `modern`'s kernels as library calls in 72
   lines, each next to the name of the kernel it replaced and what was lost
   with it. Then `modern_pytorch/TECHNICAL_REPORT.md` §3 (attention as a run-time
   dispatch decision, and the flag that quietly undoes FlashAttention), §4
   (196 launches eager, 122 scripted, 62 compiled, against 43 by hand) and §5
   (why that makes the KV cache stop paying for itself).
