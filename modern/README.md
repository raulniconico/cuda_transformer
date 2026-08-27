# Modern Transformer in pure CUDA

A LLaMA-style **decoder-only** Transformer written from scratch in CUDA C++,
using the techniques that replaced the 2017 design. No cuBLAS, no cuDNN, no
CUTLASS, no PyTorch — every kernel is in this folder.

`../vanilla` is the same exercise for *Attention Is All You Need* (2017). This
folder is the answer to "what changed since?", with the two implementations
measured on the same GPU and the same shapes.

## What is different from `../vanilla`

| 2017 (`../vanilla`) | Here | Why |
|---|---|---|
| Post-norm LayerNorm | **Pre-norm RMSNorm**, fused with the residual add | one reduction instead of two, clean identity path, one kernel instead of three |
| Sinusoidal absolute PE, added to embeddings | **RoPE**, rotating Q/K inside attention | attention sees *relative* position; extrapolates; no PE tensor |
| ReLU FFN, `4d` wide | **SwiGLU**, `~8d/3` wide, gate+up as one GEMM | better quality per parameter (Shazeer 2020) |
| Full MHA | **Grouped-query attention** | KV cache is `H/Hkv` times smaller (4× here) |
| Materialised `T×T` scores | **FlashAttention** (online softmax, fused) | `O(T)` memory instead of `O(T²)`, 2.2× faster |
| Decode by full recompute | **KV cache** + a dedicated decode kernel | 8–12× faster per token |
| One output/thread GEMM | **Register-blocked GEMM** (128×128 tile, 8×8 micro-tile, `float4`) | 9.8× faster |
| fp32 CUDA cores only | **fp16 tensor cores** (`wmma`) available for all projections | a further 3.2× on the GEMMs |
| Greedy argmax | argmax **+ top-k sampling with temperature**, on device | usable generation |
| Encoder–decoder | Decoder-only | what every current LLM is |

## Build & run

```bash
make                # ./transformer and ./test_kernels
make test           # every kernel vs a CPU reference
make run            # demo + benchmarks (fp32)
make run-tc         # same, projections on fp16 tensor cores
```

Flags: `--tc`, `--no-bench`, `--layers N`, `--d-model N`, `--heads N`,
`--kv-heads N`.

## Files

| File | Contents |
|---|---|
| `common.cuh` | error checking, warp/block reductions, guarded `float4` loads |
| `gemm.cu` | register-blocked SGEMM, decode GEMV, `wmma` fp16 tensor-core HGEMM |
| `norm.cu` | RMSNorm and fused residual-add + RMSNorm |
| `attn_io.cu` | **fused** QKV split + RoPE + KV-cache write (one kernel) |
| `flash_attn.cu` | FlashAttention prefill and Flash-Decoding single-query kernel |
| `swiglu.cu` | fused SwiGLU activation |
| `embed.cu` | embedding gather, head-merge permutation |
| `sampling.cu` | on-device argmax and top-k + temperature sampling |
| `model.h`, `model.cu` | the block, the stack, the KV cache, prefill/decode, generation |
| `main.cu` | demo + benchmarks |
| `test_kernels.cu` | CPU reference tests for every kernel |
| `TECHNICAL_REPORT.md` | full write-up: math, algorithms, measurements |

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

## Measurements (RTX 5060 Laptop, sm_120, CUDA 12.4)

```
GEMM               fp32 reg-blocked   fp16 tensor cores   (vanilla tiled: 0.93 TF)
  2048^3            8.6 TFLOP/s        27.2 TFLOP/s

attention prefill  vanilla (unfused)  flash (this folder)
  T=1024            3.256 ms, 32 MB    1.482 ms, 0 MB scratch
  T=2048            OOM-prone, 128 MB  5.585 ms, 0 MB scratch

decode step        cached             full recompute
  ctx=256           0.315 ms           3.609 ms          (11.5x)

prefill 256 tok    3.683 ms (69.5k tok/s) fp32 | 1.127 ms (227k tok/s) fp16 TC
KV cache           4.0 MB (GQA, 2 KV heads) vs 16.0 MB (full MHA) -- 4x smaller
```

All 18 kernel tests pass against CPU references (max relative error ≤ 7.4e-06
in fp32; the tensor-core kernel matches an fp16-input reference to 5.4e-06 and
differs from the fp32 reference by 1.2e-02, which is exactly fp16 input
rounding).

## References

1. Vaswani et al., *Attention Is All You Need*, NeurIPS 2017. arXiv:1706.03762
2. Touvron et al., *LLaMA*, arXiv:2302.13971
3. Zhang & Sennrich, *Root Mean Square Layer Normalization*, NeurIPS 2019. arXiv:1910.07467
4. Su et al., *RoFormer: Rotary Position Embedding*, arXiv:2104.09864
5. Shazeer, *GLU Variants Improve Transformer*, arXiv:2002.05202
6. Ainslie et al., *GQA*, EMNLP 2023. arXiv:2305.13245
7. Dao et al., *FlashAttention*, NeurIPS 2022. arXiv:2205.14135; *FlashAttention-2*, arXiv:2307.08691
8. Milakov & Gimelshein, *Online normalizer calculation for softmax*, arXiv:1805.02867
9. Kwon et al., *PagedAttention / vLLM*, SOSP 2023
10. Xiong et al., *On Layer Normalization in the Transformer Architecture*, ICML 2020
11. NVIDIA, *CUTLASS: Efficient GEMM in CUDA*; *CUDA C++ Programming Guide* (WMMA)
12. Holtzman et al., *The Curious Case of Neural Text Degeneration*, ICLR 2020
