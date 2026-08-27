# The same Transformer, on the CUDA Toolkit

A LLaMA-style decoder-only Transformer — the *same model* as
[`../modern`](../modern/), byte-for-byte the same weights and the same greedy
output — with every dense operation delegated to the libraries that ship in
the CUDA Toolkit instead of hand-written kernels.

`../vanilla` and `../modern` answer "how do these kernels work?".  This folder
answers the next question: **what do you give up, and what do you gain, by
calling the library instead?**

| | `../modern` | here |
|---|---|---|
| GEMM | register-blocked SGEMM + `wmma` HGEMM, hand-written | **cuBLAS** `GemmEx` / `GemmStridedBatchedEx` / `GemmBatchedEx` |
| arithmetic modes | fp32, fp16 tensor cores | fp32, **TF32 tensor cores**, fp16 tensor cores — a `cublasComputeType_t`, not a rewrite |
| attention | FlashAttention, fused, `O(T)` memory | batched GEMM + CUB softmax, `O(T²)` memory, **2.5–2.9× faster** here |
| reductions | hand-written butterfly shuffles | **`cub::BlockReduce`**, specialised per block size and architecture |
| argmax / top-k | hand-written block argmax + iterative k-th largest | **`cub::DeviceReduce::ArgMax`**, **`cub::DeviceRadixSort`** |
| sampling RNG | `std::mt19937` on the host, one D2H copy per token | **cuRAND** Philox on the device, **no host round trip** |
| decode step | ~60 kernel launches per token | one **CUDA graph** launch per token |

Everything else — RMSNorm, RoPE, GQA, the KV cache, SwiGLU, the fused
`add+norm`, the fused QKV projection — is unchanged, because none of it is
something a library does better.

## Build & run

```bash
make            # ./transformer and ./test_kernels
make test       # 24 tests against CPU references
make run        # demo + benchmarks, fp32
make run-tf32   # fp32 in and out, multiplies on TF32 tensor cores
make run-tc     # fp16 tensor cores, fp32 accumulate
```

Flags: `--tf32`, `--tc`, `--no-graph`, `--no-bench`, `--layers N`, `--d-model N`,
`--heads N`, `--kv-heads N`.

### Which cuBLAS gets linked matters more than anything else here

`CUDA_HOME` selects the toolkit whose **libraries** are linked (the headers
always come from the `nvcc` on `PATH`; the cuBLAS C API is stable across major
versions, its `crt/` headers are not).  The Makefile picks the newest toolkit it
finds.  This is not a detail — hand-written kernels are compiled from source for
the GPU in front of you, while cuBLAS is a *binary*, and a cuBLAS older than
your GPU has to JIT its newest PTX:

| 2048³ GEMM on this sm_120 part | fp32 | TF32 | fp16 |
|---|---|---|---|
| cuBLAS 12.4 (JIT from sm_90 PTX) | 3.5 TFLOP/s | 3.6 | 9.1 |
| cuBLAS 13.0 (native sm_120 SASS) | **10.6 TFLOP/s** | **18.1** | **36.6** |
| `../modern`, hand-written | 9.0 | — | 27.2 |

**The old cuBLAS loses to the hand-written kernel by 2.6×.** "Use the library"
is only good advice when the library knows about your hardware.

## Measurements (RTX 5060 Laptop, sm_120, CUDA 13.0 cuBLAS)

```
                             ../modern (hand-written)     here (toolkit)
GEMM 2048^3        fp32      9.0 TFLOP/s                  10.6 TFLOP/s      1.2x
                   TF32      --                           18.1 TFLOP/s      2.0x
                   fp16      27.2 TFLOP/s                 36.6 TFLOP/s      1.3x

attention prefill  T=1024    1.427 ms, 0 MB scratch       0.560 ms, 32 MB   2.5x
                   T=2048    5.421 ms, 0 MB scratch       1.900 ms, 128 MB  2.9x

prefill 256 tok    fp32      2.696 ms  (95k tok/s)        1.230 ms (208k)   2.2x
                   fp16      1.140 ms  (225k tok/s)       0.534 ms (480k)   2.1x

decode step        ctx=256   0.315 ms                     0.203 ms          1.6x
generate 32 tok    greedy    10.5 ms                      7.3 ms            1.4x
```

Faster on every axis, at one real cost: the score matrix is materialised, so
attention needs `O(T²)` scratch (32 MB at T=1024, 128 MB at T=2048) where
FlashAttention needs none.  At these context lengths that memory is free and
the tensor cores are not; past a few thousand tokens the trade reverses and
`../modern`'s kernel is the right one.  See `TECHNICAL_REPORT.md` §3.

## Files

| File | Contents |
|---|---|
| `blas.cuh`, `blas.cu` | every GEMM: projections, LM head, and both attention products, in three arithmetic modes |
| `norm.cu` | RMSNorm and fused residual-add + RMSNorm on `cub::BlockReduce` |
| `attn.cu` | fused QKV split + RoPE + KV-cache write; causal online softmax |
| `elementwise.cu` | embedding gather, head merge, SwiGLU, fp16 cast |
| `sampling.cu` | CUB argmax, CUB radix sort + cuRAND top-k draw, all on device |
| `model.h`, `model.cu` | the block, the KV cache, prefill, and the CUDA-graph decode |
| `main.cu` | demo + benchmarks, matched shape-for-shape with `../modern` |
| `test_kernels.cu` | 24 tests: CPU references, prefill-vs-decode agreement, graph-vs-eager agreement |
| `TECHNICAL_REPORT.md` | the full write-up and every measurement |

## Correctness

`make test` runs 24 checks. The strongest ones are not the elementwise
comparisons but these three:

* **prefill == prefill + cached decode** — the KV cache, the RoPE positions and
  the causal mask all have to be right for these to agree (4.1e-07).
* **graph decode == eager decode** — the captured graph, with its frozen kernel
  arguments and device-side counters, must produce exactly the token sequence
  the eager path does.
* **greedy generation matches `../modern` token for token** — 32 argmax
  decisions through a 4-layer model, identical. Two independent
  implementations, the same weights, the same answers.

## References

1. NVIDIA, *cuBLAS Library User Guide* — `cublasGemmEx`, `GemmStridedBatchedEx`,
   `GemmBatchedEx`, `cublasComputeType_t`, and "CUBLAS and row-major storage".
2. NVIDIA, *CUB: cooperative primitives for CUDA C++* — `BlockReduce`,
   `DeviceReduce::ArgMax`, `DeviceRadixSort`.
3. Merrill & Garland, *Single-pass Parallel Prefix Scan with Decoupled
   Look-back*, NVIDIA NVR-2016-002.
4. Salmon et al., *Parallel Random Numbers: As Easy as 1, 2, 3*, SC11 (Philox,
   the cuRAND generator used here).
5. Gray, *Getting Started with CUDA Graphs*, NVIDIA Developer Blog, 2019.
6. NVIDIA, *TensorFloat-32 in the A100 GPU Accelerates AI Training and HPC*.
7. Dao et al., *FlashAttention*, NeurIPS 2022, arXiv:2205.14135 — the algorithm
   this folder deliberately does *not* use, and why that is a trade rather than
   a win.
8. Milakov & Gimelshein, *Online normalizer calculation for softmax*,
   arXiv:1805.02867.
9. Touvron et al., *LLaMA*, arXiv:2302.13971; Su et al., *RoFormer*,
   arXiv:2104.09864; Ainslie et al., *GQA*, arXiv:2305.13245; Shazeer,
   *GLU Variants Improve Transformer*, arXiv:2002.05202 — the model itself,
   unchanged from `../modern`.
