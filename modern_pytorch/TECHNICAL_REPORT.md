# Modern Transformer in PyTorch — technical report

A LLaMA-style decoder-only Transformer, ported operation for operation from
[`../modern`](../modern/) (CUDA C++) to **PyTorch**, and compiled with
`torch.jit.script`. The architecture, the tensor layouts and the fusion
*boundaries* are unchanged, so this document is not about the model —
[`../modern/TECHNICAL_REPORT.md`](../modern/TECHNICAL_REPORT.md) covers that.
It is about what happens to an inference engine when you stop writing kernels
and start calling a library: which of the fifteen hand-written kernels come back
faster, which come back as nine ops each, and what is left holding the clock.

All measurements: RTX 5060 Laptop GPU (sm_120, 26 SMs, 7.5 GB), torch
2.13.0+cu130, on the same machine and the same shapes as the other folders'
reports. Read them from the benchmark tables, not from the demo lines: `main.py`
ramps the GPU clock before its first measurement precisely because a laptop
part idles low and the first number in a process otherwise reads ~30% slow.

---

## 1. What PyTorch removes, and what it takes with it

`../modern` and `../modern_triton` are kernel sets with a model wrapped around
them. This folder is a model with no kernel set at all: every arithmetic
operation is a call into code that was compiled when torch was built. The
question is not whether that is convenient — it is what it does to the engine.

| `../modern` writes by hand | Here | Net |
|---|---|---|
| `gemm.cu`: 128×128 block tile, 8×8 register micro-tile, `float4` loads, transposed A staging, a WMMA path, `tc_shapes_ok()` | `nn.Linear` | **won** — cuBLAS, and the fastest GEMM in the repo |
| `flash_attn.cu`: 380 lines of online-softmax recurrence, two parallelisations, a padded shared-memory stride | `F.scaled_dot_product_attention` | **won, conditionally** — see §3 |
| `attn_io.cu`: one kernel for QKV split + RoPE + transpose + cache write | a view, 3 slices, 2 RoPEs, 2 slice-assignments | **lost** — 1 kernel becomes ~9 |
| `norm.cu`: `add_rmsnorm`, one pass over the residual stream | `residual.add_()` then `rmsnorm()` | **lost** — 1 becomes 5 |
| `swiglu.cu`: reads `2*d_ff`, writes `d_ff` | `F.silu(gate) * up` | **lost** — 1 becomes 3 |
| `sampling.cu`: block-wide argmax; iterative top-k then softmax over k | `argmax`, `topk`, `softmax` | **drawn**, except for ties (§7) |
| `common.cuh`: 101 lines of reductions, guards, error checking | — | gone |
| a `Workspace` struct, every buffer preallocated at its maximum shape | the caching allocator | gone, and still graph-capturable |
| `-arch=compute_90`, the JIT-vs-SASS decision, a `Makefile` that can break on a new GPU | — | gone |

`ops.py` is 72 lines of code against `../modern_triton`'s 511 and `../modern`'s
725, measured the same way (blank and comment lines excluded). That ratio is
the reason anyone writes this folder's version of the model first. The rest of
this report is what the ratio costs.

Two things are *not* removed, and both are new work:

* **Scriptability.** Every function in `ops.py` is a fully annotated free
  function because `torch.jit.script` compiles the call graph recursively: one
  untyped helper, one `*args`, one dict of tensors anywhere below the module's
  `forward` and the whole module fails to compile. TorchScript is a typed
  language that happens to be a subset of Python, and the model has to be
  written in it deliberately.
* **A dispatch rule.** The GEMM dispatch `../modern` performs on `rows` and
  `use_tc` is gone — cuBLAS picks, including the M=1 GEMV. But a new one
  appears in attention, and it is worth more than the one it replaced (§3).

---

## 2. GEMM: the free win

`nn.Linear(d, out, bias=False)` stores its weight as `[out, in]` — the exact
layout `../modern` stores `W_qkv`, `W_o`, `W_gate_up` and `W_down` in, which is
why no transpose appears anywhere in `model.py`. The call is `F.linear(x, W) =
x @ W^T`, and that is cuBLAS.

```
GEMM n^3          fp32          TF32 TC       fp16 TC      vs modern (fp32/fp16)
   512^3          6.4 TFLOP/s   13.3          24.1
  1024^3          8.7           16.5          32.2
  2048^3          9.6           17.3          35.4         9.0 / 27.2
  4096^3          9.9           17.4          34.2
```

Against the other folders at 2048³: `../modern`'s hand-written register-blocked
kernel gets 9.0 TFLOP/s fp32 and 27.2 on fp16 tensor cores; `../modern_triton`
gets 6.3 and 31.9; `../toolkit` — which is also cuBLAS — gets 10.6 and 36.6.
This folder lands where `../toolkit` does, as it must: it is the same library
through a different front door. The small residual gap is `torch.matmul`'s
dispatch and the allocator, not the GEMM.

The interesting part is what is absent. There is no tile size, no `num_warps`,
no autotune sweep (`../modern_triton` pays ~6 s of it per process, and a
recompile at every new shape), no `tc_shapes_ok(rows, out_f, in_f)` guard and
no silent fp32 fallback behind it when a shape is ragged. The M=1 decode
projection — which `../modern` and `../modern_triton` both route to a separate
hand-written GEMV — is just `F.linear` with one row, and cuBLAS selects a
GEMV kernel without being asked.

---

## 3. Attention is a dispatch decision, not a kernel

`scaled_dot_product_attention` is four kernels behind one signature:
FlashAttention-2, a memory-efficient (Rabe & Staats) kernel, cuDNN's fused
attention, and a "math" fallback that computes `softmax(QK^T/√d)V` op by op —
materialising the whole `[B,H,T,T]` score matrix. Which one runs is decided at
call time from the dtype, the head dimension, the alignment, the mask, and
whether `enable_gqa=True` was passed. Nothing is printed when the answer is the
last one.

`main.py` asks the dispatcher directly — forcing one backend at a time and
naming the first that does not raise — and measures the peak allocation of the
call, which is the tell: a fused kernel allocates its output and nothing else.

```
B=1 H=8 Hkv=2 D=64, causal

              fp32, enable_gqa=True     fp32, expand K/V first    fp16, enable_gqa=True
backend       math (materialises S)     mem-efficient             flash-attn-2
  T= 128        0.111 ms   1.94 MB        0.025 ms   0.75 MB        0.013 ms   0.13 MB
  T= 256        0.108 ms   6.25 MB        0.042 ms   1.50 MB        0.011 ms   0.26 MB
  T= 512        0.170 ms  22.00 MB        0.100 ms   3.00 MB        0.023 ms   0.52 MB
  T=1024        1.103 ms  82.01 MB        0.300 ms   6.00 MB        0.058 ms   1.03 MB
  T=2048        4.745 ms 316.02 MB        1.033 ms  12.00 MB        0.174 ms   2.06 MB

for comparison, the same shapes:
  ../modern         fp32 flash kernel    1.427 ms at T=1024,  0 MB
  ../modern_triton  fp32 flash kernel    0.414 ms at T=1024,  0 MB
```

### 3.1 The flag that undoes FlashAttention

`enable_gqa=True` is the one-flag version of grouped-query attention — the
thing `../modern`'s kernel gets for free by indexing `kv_head = head / (H /
Hkv)` when it loads a K tile. On this build **no fused backend implements it at
fp32**: flash and cuDNN are fp16/bf16 only, and the memory-efficient kernel
declines the grouped case. So an fp32 model that passes the convenient flag
gets the math backend and a score matrix that is quadratic in the context:
82 MB at T=1024, 316 MB at T=2048, ~5 GB at T=8192.

Expanding K and V first — a `repeat_interleave` to `[B,H,ctx,D]`, which is
*linear* in the context — hands the memory-efficient kernel a shape it accepts,
and costs 3.7× less time and 14× less memory at T=1024, including the
expansion inside the measurement. That is this folder's one dispatch rule, in
`ops.attention`:

* **prefill at fp32** → expand K/V, take the memory-efficient kernel;
* **decode (T = 1)** → keep the flag: the score matrix is `[B,H,1,ctx]`, a few
  KB, and copying the whole K cache would cost more than the attention;
* **fp16** → keep the flag: FlashAttention-2 implements GQA itself.

`test_ops.py` asserts the outcome rather than the reasoning: the peak
allocation of `ops.attention` at T=1024 must be under a quarter of a bare
`enable_gqa=True` call's. If a future torch teaches the fused backends GQA at
fp32, the branch becomes dead weight and the test keeps passing; if a future
torch withdraws a backend, the test fails and says so.

### 3.2 What the trade actually is

`../modern` and `../modern_triton` allocate **zero** scratch for attention:
FlashAttention never forms `S`. This folder allocates `B*H*ctx*D*4` bytes for
the expanded K and V — 6 MB at T=1024 against the 32 MB an unfused score matrix
would need at the same shape, and unlike that matrix it grows linearly. It is
the same *kind* of trade `../toolkit` makes and reports (it materialises `S` to
put both products on the tensor cores) but a much cheaper one, and at fp16 it
disappears entirely: flash-attn-2 takes the grouped layout as it stands and
allocates only its output.

The fp16 column is worth stating plainly. 0.058 ms at T=1024 is **7.1× faster
than `../modern_triton`'s fp32 flash kernel and 24× faster than `../modern`'s**,
on a kernel neither folder can write in an afternoon. This is the one place
where "call the library" is not a compromise: it is the best attention in the
repository, by a margin nothing here closes.

---

## 4. Everything else was fused, and now it is not

`../modern` fuses aggressively because the model is memory-bound: `add_rmsnorm`
touches the residual stream once instead of three times, `qkv_rope_cache` reads
the projection output once and writes K and V straight to their cache slots,
`swiglu` reads `2*d_ff` and writes `d_ff` with no temporary. None of those
fusions is expressible as a library call, so each becomes a chain of ops:

| `../modern` kernel | ops here | why it cannot fuse |
|---|---|---|
| `add_rmsnorm` | `add_`, `pow`, `mean`, `rsqrt+mul`, `mul` | the residual is a real tensor the next block reads |
| `qkv_rope_cache` | view, 3 slices, 2× (2 mul, 2 mul-sub/add, `cat`), 2 cache writes | each op must produce a materialised result |
| `swiglu` | `silu`, `mul` | `silu`'s output is a real `[rows, d_ff]` tensor |
| `merge_heads` | `transpose` + `reshape` | free metadata, then the copy `reshape` is forced to make |

Counted with the profiler, one decode step at ctx=256 (4 layers):

```
                        kernels launched     step time     tok/s
  eager                       196            1.482 ms       675
  torch.jit.script            122            1.040 ms       962
  torch.compile                62 (+8 copies) 0.461 ms     2169
  ../modern (CUDA C++)         43            0.315 ms      3175
  ../modern_triton              43            0.767 ms      1304
```

and one 256-token prefill: 164 kernels eager, 90 scripted, 54 compiled.

This is the clearest statement of what each layer of PyTorch's JIT stack is
for. **TorchScript** is a graph, not a compiler back end: its TensorExpr fuser
fuses adjacent element-wise chains it can prove safe — which removes 38% of the
launches and 30% of the step — but it cannot invent `qkv_rope_cache`, and it
does not touch the library calls at all. **Inductor** (`torch.compile`)
generates Triton kernels for the whole graph and recovers most of the rest: 62
launches, within 1.4× of the hand-fused CUDA engine, from source that contains
no kernel. It gets there by writing exactly the kernels `../modern_triton`
wrote by hand, which is a fair summary of what the last five years of this
stack were for.

---

## 5. The host is the bottleneck, again, and worse

```
decode step, ctx=256, 4 layers

  eager (Python dispatches 196 kernels)        1.482 ms       675 tok/s
  torch.jit.script (122)                       1.040 ms       962 tok/s
  the same 122 kernels from a CUDA graph       0.273 ms      3663 tok/s
  torch.compile (62)                           0.461 ms      2169 tok/s
  ../modern (C++ launches, 43 kernels)         0.315 ms
  ../toolkit (cuBLAS + CUDA graphs)            0.203 ms
```

The scripted step does 0.273 ms of GPU work in 1.040 ms of wall time: **74% of
the decode step is host launch overhead**, about 6 µs per launch. `../modern`
pays ~3 µs from C++ and issues a third as many; `../modern_triton` pays ~12 µs
from Python and also issues 43. This folder is slower than both at decoding for
one reason only, and it is not the kernels: it issues 122 of them from Python.

### 5.1 The KV cache stops paying for itself

```
                    cached step    full recompute    speedup
  ctx = 128           1.041 ms        0.923 ms        0.9x
  ctx = 256           1.028 ms        1.343 ms        1.3x

  ../modern           0.288 ms        2.491 ms        8.7x   (ctx = 128)
  ../modern_triton                                    2.1x   (ctx = 256)
```

At ctx=128 **the KV cache is slower than recomputing the whole prefix**. It is
not a bug and the cache is not broken: a cached step and a 128-token recompute
issue nearly the same number of kernels, and when the step is launch-bound the
one with more arithmetic per kernel wins. The KV cache removes `O(t²)`
arithmetic the GPU was never the constraint on.

This is the same effect `../modern_triton` reports (11.5× in CUDA becoming 2.1×
in Python), one step further along, and it is the reason to distrust any
headline speed-up quoted without a launch count. The fixes are known and both
appear above: fewer, larger kernels (`torch.compile`, 3.2×) or no host in the
loop at all (CUDA graphs, 3.8× — and `torch.compile(mode="reduce-overhead")` is
the same thing with the graph capture done for you). Neither this folder nor
`../modern` uses graphs in `generate`, because the comparison is between op
sets; the graph number is printed as a diagnostic.

---

## 6. Precision: one context manager, and one surprise

`../modern` implements its fp16 path explicitly — an fp16 copy of every weight,
a cast kernel for the activations, a `tc_shapes_ok()` guard, and a silent fp32
fallback when a shape is ragged. `../modern_triton` keeps that structure and
replaces the guard with an operand dtype. Here it is `torch.autocast("cuda",
dtype=torch.float16)` around the call, and the fp32 model is unchanged: the
projections run in fp16, the norms, the softmax and the residual stream stay
fp32 because autocast's op list says so. The RoPE tables are fp32, so `q` and
`k` promote back to fp32 on their way into the cache — the same arrangement
`../modern` arrives at deliberately.

```
                       eager        jit         compile
  fp32   prefill 256   1.460 ms    1.346 ms     1.231 ms
         decode step   1.482 ms    1.040 ms     0.461 ms
  TF32   prefill 256   1.540 ms    1.312 ms     1.192 ms
         decode step   1.476 ms    1.045 ms     0.452 ms
  fp16   prefill 256   1.595 ms    0.831 ms     0.526 ms
         decode step   1.443 ms    0.964 ms     0.470 ms
```

The surprise is the first column: **under eager, autocast is slower than fp32**
(1.595 vs 1.460 ms on the prefill). Autocast is a dispatch-key layer that
inspects and casts operands op by op, from Python, and at this model size that
per-op work costs more than fp16 saves. Under TorchScript the same flag is
worth 1.62×, and under inductor 2.34× — because there the casts are inside the
compiled graph and the arithmetic is what is left. A precision flag is not a
property of the arithmetic; it is a property of the arithmetic *and* who is
dispatching it.

TF32 is the flag with no work behind it at all —
`torch.backends.cuda.matmul.fp32_precision = "tf32"` — and it does almost
nothing to the *engine* (1.312 vs 1.346 ms scripted) while nearly doubling the
raw GEMM (17.3 vs 9.6 TFLOP/s at 2048³). At d_model=512 the projections are not
where the time is; the launches are.

All three precisions emit the same 32 greedy token ids.

---

## 7. Verification

`test_ops.py` is the sibling of `../modern/test_kernels.cu` and
`../modern_triton/test_kernels.py`: the same shapes, including the deliberately
ragged ones (M=67, N=130, K=71; T=70 against T_max=96; d_ff=300), with every
reference computed on the CPU in float64.

What is being tested is different, though, and it is worth being explicit. In
those folders a test asks *does this kernel compute the mathematics?*. Here the
mathematics belongs to cuBLAS and to SDPA, and the questions that can actually
fail are about convention and wiring: is RoPE the rotate-half variant at the
*absolute* position; does the cache get written at `pos0`; does GQA pair head
`h` with kv head `h // (H/Hkv)`; is the causal diagonal in the right place when
a prefill extends a filled cache (it is not where `is_causal=True` puts it);
does `merge_heads` permute rather than reshape in place.

```
27 tests, all passing.  Highlights:

  linear (ragged, +bias)                 1.99e-06
  attention (causal, GQA)                7.57e-07
  attention (pos0 = 20, masked)          6.47e-07
  attention fp16 (flash-attn-2)          9.67e-04   (vs an fp32 float64 reference)
  SDPA dispatch stays sub-quadratic      6.0 MB vs 82.0 MB at T=1024
  full forward vs float64 reference      7.10e-07
  KV-cache decode == full prefill        3.80e-07
  torch.jit.script == eager              bitwise
  torch.compile == eager                 5.95e-07   (not bitwise: inductor
                                                     fuses reductions differently)
```

Three cross-checks carry more weight than the unit tests:

1. **Bitwise identity with `../modern_triton`'s weights.** The initialiser
   draws from a generator with the same seed, in the same order, with the same
   shapes and standard deviations. The two engines then emit the **same 32
   greedy token ids** — as do the eager, scripted, compiled and autocast runs
   here. Four execution modes and two folders agreeing token for token is a
   stronger statement than any tolerance.
2. **`torch.jit.script == eager`, bitwise.** It has to be: scripting changes
   who issues the kernels, not which kernels. A tolerance here would mean the
   fuser had changed the arithmetic.
3. **A cached decode step equals re-prefilling the same sequence** (3.8e-07),
   which is the only test that can catch a cache written at the wrong position
   or a mask off by one.

### 7.1 One thing that is genuinely worse

`torch.topk` does not define the order among equal values, and returns a
different one on CPU than on CUDA. `../modern`'s kernel defines a total order —
value descending, then index ascending — and reproduces it on every run and
every device. So top-k *sampling from a distribution with exact ties* is
reproducible in the CUDA folders and is not here, and `test_ops.py` can only
assert that the selected set is *a* valid top-k. On real logits ties do not
occur; on a freshly initialised or heavily quantised model they do.

---

## 8. Reading order

1. `ops.py` — every operation, next to the name of the kernel it replaced and
   what happened to it. 72 lines, and the whole argument of the folder.
2. `model.py` — the block and the stack. Compare against
   `../modern_triton/model.py`: same order of operations, no `Workspace`, no
   GEMM dispatch, and a KV cache that lives in the block that owns it.
3. §3 above, then `ops.attention` — the dispatch rule and the measurement that
   forced it.
4. §4 and §5 — the launch counts, which are the reason this engine decodes
   slower than the one it was ported from.
5. `test_ops.py` — in particular the three cross-checks in §7.

---

## 9. Summary

| | `../modern` | `../modern_triton` | here (`jit`) | here (`compile`) |
|---|---|---|---|---|
| GEMM 2048³ fp32 / fp16 TC | 9.0 / 27.2 TFLOP/s | 6.3 / 31.9 | **9.6 / 35.4** | same |
| attention T=1024, fp32 | 1.427 ms, 0 MB | 0.414 ms, 0 MB | 0.300 ms, 6 MB | same |
| attention T=1024, fp16 | — | — | **0.058 ms**, 1 MB | same |
| prefill 256, fp32 | 2.696 ms | 1.670 ms | 1.346 ms | **1.231 ms** |
| prefill 256, fp16 | 1.127 ms | 1.140 ms | 0.831 ms | **0.526 ms** |
| decode step, ctx=256 | **0.315 ms** | 0.767 ms | 1.040 ms | 0.461 ms |
| kernels per decode step | **43** | 43 | 122 | 62 |
| lines of kernel/op code | 725 | 511 | **72** | 72 |
| build / warm-up | nvcc, offline | ~6 s autotune per process | 0.09 s | 1.1 s + ~1.6 s |

The arithmetic is not the problem and has not been for some time: every
individual operation in this folder is at least as fast as its hand-written
counterpart, and the fp16 attention is faster than anything else in the
repository by an order of magnitude. What a kernel set buys, at this model
size, is *the right to decide how many kernels there are* — and that is the
whole of the 0.315 ms against 1.040 ms. `torch.compile` buys most of it back
for 1.1 s of compilation, which is the honest recommendation this folder ends
on: write the model in PyTorch, measure the launch count, and reach for a
kernel only where the compiler cannot reach.

## References

1. Paszke et al., *PyTorch: An Imperative Style, High-Performance Deep Learning Library*, NeurIPS 2019. arXiv:1912.01703
2. Ansel et al., *PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation*, ASPLOS 2024
3. Dao et al., *FlashAttention*, NeurIPS 2022. arXiv:2205.14135; *FlashAttention-2*, arXiv:2307.08691
4. Rabe & Staats, *Self-attention Does Not Need O(n²) Memory*, arXiv:2112.05682
5. Ainslie et al., *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*, EMNLP 2023. arXiv:2305.13245
6. Su et al., *RoFormer: Enhanced Transformer with Rotary Position Embedding*, arXiv:2104.09864
7. Zhang & Sennrich, *Root Mean Square Layer Normalization*, NeurIPS 2019. arXiv:1910.07467
8. Shazeer, *GLU Variants Improve Transformer*, arXiv:2002.05202
9. Touvron et al., *LLaMA: Open and Efficient Foundation Language Models*, arXiv:2302.13971
10. Micikevicius et al., *Mixed Precision Training*, ICLR 2018. arXiv:1710.03740
