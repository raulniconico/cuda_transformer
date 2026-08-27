# Transformers from scratch in pure CUDA

Two complete Transformer inference engines written in CUDA C++ with **no
cuBLAS, cuDNN, CUTLASS, Thrust or PyTorch** — every matrix multiply, softmax,
normalisation, activation and attention kernel is hand-written here.

| Folder | Model | Point |
|---|---|---|
| [`vanilla`](../vanilla/) | Encoder–decoder Transformer, Vaswani et al. 2017 | the textbook formulation, kernel by kernel |
| [`modern`](../modern/) | LLaMA-style decoder-only | what replaced it: RMSNorm, RoPE, GQA, SwiGLU, FlashAttention, KV cache, register-blocked GEMM, tensor cores |

Each folder is self-contained (its own `Makefile`, kernels, model, demo, tests)
and carries a `README.md` and a `TECHNICAL_REPORT.md`. Every CUDA function is
documented in the source with **how its algorithm works and where it comes
from**; the reports index all of them and give the measurements.

## Quick start

```bash
cd vanilla && make test && make run     # textbook implementation
cd ../modern && make test && make run   # modern implementation
make run-tc                             # ... with fp16 tensor cores
```

The default build emits **PTX for `compute_90`** and lets the driver JIT it, so
it runs on GPUs newer than the installed CUDA toolkit (developed on an sm_120
Blackwell part with CUDA 12.4, which cannot be targeted directly). For a known
GPU, `make ARCHFLAGS="-arch=sm_86"` builds real SASS.

Both engines use randomly initialised weights: they are complete forward
passes and generation loops, not trained models, so the token ids they emit are
meaningless by construction. Correctness is established against CPU references
instead — 13 kernel tests in `vanilla`, 18 in `modern`, all passing.

## What the comparison shows

Measured on the same GPU (RTX 5060 Laptop, sm_120, CUDA 12.4), same shapes:

| | vanilla | modern | |
|---|---|---|---|
| GEMM 2048³ | 0.93 TFLOP/s | 8.6 TFLOP/s fp32 · 27.2 TFLOP/s fp16 TC | **29×** |
| attention, T=1024 | 3.256 ms, 32 MB scratch | 1.482 ms, **0 MB** scratch | 2.2× and `O(T²)`→`O(T)` memory |
| decode step, ctx=256 | full recompute, 3.609 ms | KV cache, 0.315 ms | **11.5×** |
| KV cache size | full MHA | GQA, `H/H_kv` = 4 heads shared | **4× smaller** |

A result the vanilla report does not hide: its *textbook* shared-memory tiled
GEMM is **slower than the naive kernel** on this hardware (0.93 vs 1.13
TFLOP/s), because one output per thread makes it shared-memory-bandwidth bound
while the naive kernel's reuse is served free by L1/L2. That negative result is
what motivates the register-blocked kernel in `modern`, which is 9.3× faster.
Similarly, `modern`'s FlashAttention kernel was 3.1× slower than its final
form until a 32-way shared-memory bank conflict was removed by padding the K
tile stride — both numbers are in the report.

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
