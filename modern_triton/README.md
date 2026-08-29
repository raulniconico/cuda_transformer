# Modern Transformer in Triton

The same LLaMA-style **decoder-only** Transformer as [`../modern`](../modern/),
kernel for kernel, written in **Triton** instead of CUDA C++. Same layouts,
same fusion boundaries, same dispatch rules, same tests — so any difference in
a measurement is a difference between the two kernel sets and nothing else.

`../modern` is the answer to "what replaced the 2017 design?". This folder is
the answer to a different question: **what does that engine cost to write, and
what does it cost to run, if you never name a thread?**

## The short version

Triton wins on the two kernels whose hand-written CUDA versions are the hardest
to get right, loses on the one whose CUDA version is a textbook exercise, and
introduces a new bottleneck that has nothing to do with the GPU.

| | `../modern` (CUDA C++) | here (Triton) | |
|---|---|---|---|
| FlashAttention prefill, T=1024, fp32 | 1.427 ms | **0.414 ms** | 3.4× faster |
| … same kernel, one string changed to TF32 | *not available* | **0.105 ms** | 13.6× |
| GEMM 2048³, strict fp32 | **9.0 TFLOP/s** | 6.3 | 1.4× slower |
| GEMM 2048³, fp16 tensor cores | 27.2 TFLOP/s | **31.9** | 1.17× |
| prefill 256 tokens, fp32 | 2.696 ms | **1.670 ms** | |
| decode step, ctx=256 | **0.315 ms** | 0.767 ms | 2.4× slower… |
| … the same step from a CUDA graph | — | **0.230 ms** | …because it is host-bound |
| lines of kernel code (blanks/comments excluded) | 729 | **511** | 0.70× |

Two of those rows are the whole story:

* **Attention.** `../modern/flash_attn.cu` computes both `QK^T` and `PV` as
  scalar FMA loops with a hand-assigned lane mapping, because expressing them
  as tensor-core operations in `wmma` inside an online-softmax loop is a
  serious undertaking. In Triton they are two `tl.dot` calls and therefore run
  on the tensor cores by default. That is the 3.4×, and it is available at
  strict IEEE fp32 (max rel err 5.3e-07 against a float64 reference).
* **Decode.** The GPU work is 0.230 ms. The measured step is 0.767 ms. The
  difference is 43 kernel launches going through the Python interpreter, one
  of them per projection per layer. `../modern` issues the same 43 launches
  from C++ and pays ~3 µs each instead of ~14 µs.

## What is different from `../modern`

The model is identical — RMSNorm, RoPE, GQA, SwiGLU, FlashAttention, KV cache,
fp16 tensor cores, top-k sampling. What changed is what the kernels are made of.

| `../modern` | Here | Consequence |
|---|---|---|
| 128×128 block tile, 8×8 register micro-tile, `float4` loads, all written out | `BLOCK_M`/`BLOCK_N`/`BLOCK_K` + `triton.autotune` | the tile tracks the shape and the GPU instead of being frozen |
| `__shfl_xor_sync` butterfly + shared staging + a subtle extra `__syncthreads()` | `tl.sum` / `tl.max` | ~25 lines of `common.cuh` deleted, and one class of race with it |
| `wmma` fragments, `tc_shapes_ok()`, silent fp32 fallback on ragged shapes | operand dtype, and `input_precision=` | tensor cores at *every* shape; no fallback to forget |
| K tile declared `[BC][D+1]` to dodge a 32-way bank conflict | — | the bug is inexpressible; so is the fix |
| `ldg4()`: bounds- and alignment-guarded 128-bit loads | masked `tl.load` | vector width is inferred, not asserted |
| split-K decode merged across warps in shared memory | split-K merged across programs, through HBM | Triton's one real restriction: the block is the unit |
| `-arch=compute_90 -code=compute_90` and a JIT-vs-SASS decision | compiled for the GPU that is present | but ~6 s of autotune per process, and a recompile per new shape |

## Build & run

There is nothing to build.

```bash
make deps           # torch + numpy (triton ships with torch)
make test           # every kernel vs a CPU reference in float64
make run            # demo + benchmarks (fp32, CUDA cores)
make run-tf32       # ... fp32 I/O with tl.dot on the TF32 tensor cores
make run-tc         # ... projections in fp16 on the tensor cores
```

Flags: `--tc`, `--tf32`, `--no-bench`, `--layers N`, `--d-model N`,
`--heads N`, `--kv-heads N`.

Read timings from the *second* run: compiled kernels are cached in `~/.triton`,
but the autotune sweep re-runs in every process. `make distclean` drops the
cache to time a cold start.

## Files

| File | Contents |
|---|---|
| `gemm.py` | autotuned blocked matmul, decode GEMV, the fp16/TF32 tensor-core paths |
| `norm.py` | RMSNorm and fused residual-add + RMSNorm |
| `attn_io.py` | **fused** QKV split + RoPE + KV-cache write (one kernel) |
| `flash_attn.py` | FlashAttention prefill and Flash-Decoding, with the split-K merge |
| `swiglu.py` | fused SwiGLU activation |
| `embed.py` | embedding gather, head-merge permutation |
| `sampling.py` | on-device argmax and top-k + temperature sampling |
| `kernels.py` | the launcher API — the counterpart of `../modern/kernels.cuh` |
| `model.py` | the block, the stack, the KV cache, prefill/decode, generation |
| `main.py` | demo + benchmarks |
| `test_kernels.py` | CPU references for every kernel, plus two end-to-end checks |
| `TECHNICAL_REPORT.md` | full write-up: what Triton generates, and the measurements |

`torch` appears here only where `cudaMalloc` appears in `../modern`: it
allocates and it holds shapes. No torch operator computes any part of the
model — the test suite's references are the only torch math in the folder.

## Model

```
h        = RMSNorm(residual) * w_attn
qkv      = h @ W_qkv^T                      (one fused GEMM for Q, K and V)
q,k      = RoPE(q), RoPE(k)                 (fused with the split and the cache write)
a        = FlashAttention(q, K_cache, V_cache)   (causal, grouped-query)
residual = residual + a @ W_o^T
h        = RMSNorm(residual) * w_ffn        (fused with the add above)
residual = residual + (SiLU(gate) * up) @ W_down^T
...
logits   = (RMSNorm(residual) * w_final) @ E^T
```

## Measurements (RTX 5060 Laptop, sm_120, torch 2.13 / triton 3.7.1)

```
GEMM              fp32 (ieee)   TF32 TC      fp16 TC     modern fp32 / fp16
  2048^3           6.3 TFLOP/s   16.2         31.9        9.0 / 27.2

attention prefill  fp32          TF32         scratch     modern fp32
  T=1024           0.414 ms      0.105 ms     0 MB        1.427 ms
  T=2048           1.503 ms      0.322 ms     0 MB        5.585 ms

prefill 256 tok    1.670 ms fp32 | 0.846 ms TF32 | 1.140 ms fp16 TC
decode step        0.767 ms eager | 0.230 ms from a CUDA graph  (ctx=256)
KV cache           4.0 MB (GQA, 2 KV heads) vs 16.0 MB (full MHA) -- 4x smaller
first call         ~6 s to autotune the stack, +~9 s for the decode shapes
```

All 26 kernel tests pass against float64 CPU references (max rel err ≤ 7.4e-06
in fp32; the fp16 kernel matches an fp16-input reference to 3.8e-06 and differs
from the fp32 reference by 1.5e-02, which is exactly fp16 input rounding). Two
of the tests are end to end: the whole stack against a torch reference model
(1.1e-06), and a KV-cached decode step against re-prefilling the same sequence
(4.9e-07). The fp32 and fp16 engines emit the *same* 32 greedy tokens.

## References

1. Tillet, Kung & Cox, *Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations*, MAPL 2019
2. Vaswani et al., *Attention Is All You Need*, NeurIPS 2017. arXiv:1706.03762
3. Touvron et al., *LLaMA*, arXiv:2302.13971
4. Zhang & Sennrich, *Root Mean Square Layer Normalization*, NeurIPS 2019. arXiv:1910.07467
5. Su et al., *RoFormer: Rotary Position Embedding*, arXiv:2104.09864
6. Shazeer, *GLU Variants Improve Transformer*, arXiv:2002.05202
7. Ainslie et al., *GQA*, EMNLP 2023. arXiv:2305.13245
8. Dao et al., *FlashAttention*, NeurIPS 2022. arXiv:2205.14135; *FlashAttention-2*, arXiv:2307.08691
9. Milakov & Gimelshein, *Online normalizer calculation for softmax*, arXiv:1805.02867
10. Dao et al., *Flash-Decoding for long-context inference*, 2023
11. Kwon et al., *PagedAttention / vLLM*, SOSP 2023
12. Holtzman et al., *The Curious Case of Neural Text Degeneration*, ICLR 2020
13. Micikevicius et al., *Mixed Precision Training*, ICLR 2018
