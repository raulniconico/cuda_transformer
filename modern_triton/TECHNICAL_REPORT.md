# Modern Transformer in Triton — technical report

A LLaMA-style decoder-only Transformer, ported kernel for kernel from
[`../modern`](../modern/) (CUDA C++) to **Triton**. The architecture, the
tensor layouts, the fusion boundaries and the dispatch rules are unchanged, so
this document is not about the model — [`../modern/TECHNICAL_REPORT.md`](../modern/TECHNICAL_REPORT.md)
covers that. It is about what happens to an inference engine when the unit of
programming stops being the thread and becomes the block.

All measurements: RTX 5060 Laptop GPU (sm_120, 26 SMs, 7.5 GB), torch 2.13.0
+cu130, triton 3.7.1, on the same machine and the same shapes as the CUDA
folders' reports.

---

## 1. What Triton actually removes

A Triton kernel is a program over *tiles*. You declare that one program
instance computes a `BLOCK_M × BLOCK_N` piece of the output, and you write the
arithmetic on whole tiles: `tl.load`, `tl.dot`, `tl.sum`, `tl.store`. There is
no `threadIdx`, no `__shared__`, no `__syncthreads()`, no shuffle. The
compiler picks the thread mapping, the shared-memory layout and its swizzle,
the vector width of every load, the register allocation of the accumulators,
and the software-pipelining depth. `num_warps` and `num_stages` are the only
two exposed knobs, and `triton.autotune` chooses those too.

Concretely, against `../modern`:

| What `../modern` writes by hand | What replaces it | Where |
|---|---|---|
| Global→shared→register→accumulator blocking, 128×128 tile, 8×8 micro-tile, transposed A staging | `BLOCK_M`, `BLOCK_N`, `BLOCK_K` and a config list | `gemm.py` |
| `float4` / `LDG.E.128` loads plus `ldg4()`'s bounds-and-alignment guard | masked `tl.load`; the compiler proves the vector width | everywhere |
| Butterfly `__shfl_xor_sync` reduction, two-stage block reduce, the extra barrier that lets scratch be reused | `tl.sum`, `tl.max` | `norm.py`, `sampling.py` |
| `wmma::fragment`, `load_matrix_sync`, `mma_sync`, `col_major` fragment tricks, `tc_shapes_ok()` | operand dtype and `input_precision=` | `gemm.py`, `flash_attn.py` |
| `Ks[BC][D+1]` — a padded stride to break a 32-way bank conflict | nothing; shared memory is never addressed | `flash_attn.py` |
| Per-round `__syncthreads()` around a shared `kval[r]` | a `tl.where(arange == r, ...)` register vector | `sampling.py` |
| `-arch=compute_90 -code=compute_90` and the JIT-vs-SASS decision | compilation for whatever GPU is present | `Makefile` |

The last row of `common.cuh` worth noting is the one that disappears entirely:
`common.cuh` has no Triton counterpart. Its 101 lines are error checking,
reductions and guarded vector loads — all three are language features here.

**Code size.** Excluding blanks and comments, the kernel set is 729 lines of
CUDA C++ (`gemm.cu`, `norm.cu`, `swiglu.cu`, `attn_io.cu`, `flash_attn.cu`,
`sampling.cu`, `embed.cu`, `common.cuh`, `kernels.cuh`) against 511 lines of
Triton — 0.70×. That is a real but unspectacular reduction, and it understates
the difference in *kind*: what is gone is disproportionately the part that is
hard to get right and easy to get subtly wrong.

---

## 2. GEMM: the one clear loss

```
                   fp32 (ieee)      TF32 tensor cores    fp16 tensor cores
  512^3            3.8 TFLOP/s      12.6                 12.4
  1024^3           5.3              16.8                 33.2
  2048^3           6.3              16.2                 31.9
  4096^3           6.4              15.0                 29.0

  for comparison, same GPU, same shapes:
  ../vanilla shared-memory-tiled fp32                     0.93 TFLOP/s
  ../modern  register-blocked fp32 / wmma fp16            9.0 / 27.2
  ../toolkit cuBLAS fp32 / TF32 / fp16                    10.6 / 18.1 / 36.6
```

**At strict fp32 Triton loses to the hand-written kernel: 6.3 against 9.0
TFLOP/s, a factor of 1.4.** This is the honest negative result of the folder.
`tl.dot(..., input_precision="ieee")` has to synthesise a full-precision fp32
matrix product out of the FMA pipe, and it does not reproduce what
`sgemm_rt_kernel` gets from 64 accumulator registers per thread and a
hand-chosen 8×8 outer product. If you want peak fp32 on CUDA cores, the CUDA
C++ is still worth writing.

At every other precision the ordering reverses or ties. On fp16 tensor cores
Triton reaches 31.9 TFLOP/s against `wmma`'s 27.2 — a 90-line hand-written
kernel matched, and beaten, by a dtype. The TF32 column has no counterpart in
`../modern` at all: reaching it there would mean a third `wmma` kernel with
`precision::tf32` fragments, so it was never written.

### 2.1 Two ways the autotuner costs you

**The cache key does not include the dtype.** `triton.autotune` keys its chosen
config on the *values* of the arguments named in `key=`, and an operand's dtype
is not an argument value. With `key=['M','N','K','PREC']`, an fp16 call
inherits the config tuned for the fp32 call at the same shape. The two do not
want the same tile — measured at 512³ here, the fp32 path picks
`BLOCK 128×128×32` with 8 warps and the fp16 path picks `32×64×32` with 4, and
running fp16 under the fp32 choice costs about **1.2×** (16.1 against 19.1
TFLOP/s). Modest at this shape, unbounded in principle, and silent either way.
The `DTYPE` constexpr threaded through `_matmul_kernel` and `_gemv_kernel`
exists only to separate those cache entries. `../modern/gemm.cu` cannot make
the mistake: its tile shape is a template parameter, so the fp16 and fp32
kernels are different functions by construction.

**The lookup itself is not free.** Going through the autotune wrapper costs
**6.2 µs per call** against launching the identical chosen config directly —
measured at 512³ fp16, where the kernel is 14.3 µs, so the bookkeeping is 30%
on top. That is invisible on a 2048³ GEMM and decisive on a decode step, which
issues 43 launches of a few microseconds each; see §5, where adding autotuning
to the GEMV kernel nearly halved GPU time and *raised* end-to-end latency.

---

## 3. Attention: the one clear win

```
FlashAttention prefill, B=1, H=8, D=64, causal

  T        Triton fp32   Triton TF32   ../modern fp32   ../vanilla (unfused)
  128      0.022 ms      0.025 ms      —                —
  256      0.044         0.024         —                —
  512      0.126         0.037         —                —
  1024     0.414         0.105         1.427 ms         3.256 ms, 32 MB
  2048     1.503         0.322         5.585 ms         128 MB, OOM-prone

  scratch: 0 MB in both fused implementations, at every T.
```

**Triton's FlashAttention is 3.4× faster than the hand-written CUDA one at
T=1024, at strict IEEE fp32** (max rel err 5.3e-07 against a float64
reference), and 13.6× faster if `tl.dot` is allowed TF32. It is also faster
than `../toolkit`'s cuBLAS-based attention (0.560 ms at T=1024) while using
none of the 32 MB of scratch that one needs.

The reason is narrow and worth stating precisely. `../modern/flash_attn.cu`
computes `QK^T` and `PV` as **scalar FMA loops on the CUDA cores**, with a
hand-assigned lane mapping that flips between the two products — lane *j*
scores key *j* for the first, lane *i* owns head dimensions *i, i+32, …* for
the second. It is a good kernel; that mapping is exactly right for a warp
doing scalar work. But it is scalar work. Writing those two products as
tensor-core operations means `wmma` fragments inside an online-softmax loop
whose `P` operand is produced in registers a tile at a time, and that is a hard
kernel to write. So it was not written.

In Triton both products are `tl.dot` on tiles, which is the tensor-core path by
default. The 3.4× is not Triton generating better scalar code; it is Triton
making a much better algorithm cheap enough to reach.

### 3.1 The bank conflict that cannot be written

`../modern/flash_attn.cu` declares its K tile with a stride of `D + 1`:

```c
  const int ks = D + 1;   // NOT D
```

with a comment recording that at stride `D` every lane of the scoring loop
lands in the same shared-memory bank — a 32-way conflict that made the kernel
**3.1× slower**. That is the single largest performance bug in the CUDA
folders' history, and finding it required knowing that shared memory has 32
banks of 4 bytes and that `D` is a multiple of 32 for every real head
dimension.

A Triton program never names a shared-memory address, so it cannot express
either the bug or its fix. This is the clearest case for the model: the class
of error is removed, not the instance.

### 3.2 The tile that matters 8×

Autotuning the prefill kernel is not a nicety. At T=1024, D=64:

| config | fp32 "ieee" | TF32 |
|---|---|---|
| `BLOCK_M=64, BLOCK_N=64`, 4 warps | 3.893 ms | **0.102 ms** |
| `BLOCK_M=32, BLOCK_N=64`, 4 warps | **0.445 ms** | 0.115 ms |
| `BLOCK_M=64, BLOCK_N=64`, 8 warps, 3 stages | 0.453 ms | 0.211 ms |
| `BLOCK_M=128, BLOCK_N=64`, 8 warps | 3.493 ms | 0.138 ms |

**8.7× between the best and worst tile at fp32 — and the best tile for fp32 is
not the best tile for TF32.** A hand-written kernel has to pick one.
`../modern` picks `WARPS=4, BC=32` and lives with it; parameterising over the
alternatives would mean a template instantiation per combination. Here it is a
list of eight `triton.Config`s and the first call at each shape measures them.

### 3.3 Where the block model costs something

`../modern`'s Flash-Decoding splits the KV cache across the **8 warps of one
block**, so the eight partial `(m, l, acc)` states are merged in shared memory,
inside the same launch. Triton offers no intra-block cross-program
communication, so the split has to become a grid dimension and the merge a
second kernel over a scratch tensor in HBM: `_flash_decode_partial` then
`_flash_decode_combine`.

The cost is small — `(2 + D)` floats per (head, split), 18 KB at this config,
against the 32 MB a materialised score matrix would take — but it is a real
structural restriction, and it is the general shape of Triton's one limitation:
**the block is the unit of programming, and anything finer or coarser has to be
expressed as more blocks.** Warp specialisation, producer/consumer pipelines
across warps within a block, and cluster-level cooperation are not available.

---

## 4. Precision is a decision, and Triton makes it silently

`tl.dot` on fp32 operands defaults to **TF32**, i.e. a 19-bit mantissa on the
tensor cores. Nothing in the source says so. The first version of
`flash_attn.py` inherited that default and produced a max relative error of
**3.3e-03** against the float64 reference — a number that passes an eyeball
test and fails a real one.

Every `tl.dot` in this folder therefore names its `input_precision` explicitly,
and the test suite checks both:

```
  flash prefill (causal, GQA)        max rel err = 5.3e-07   (ieee)
  flash prefill on TF32              max rel err = 1.3e-03   (tl.dot's default)
  matmul (aligned fast path)         max rel err = 7.4e-06   (ieee)
  matmul on TF32 tensor cores        max rel err = 1.0e-02
  hgemm fp16 tensor cores            max rel err = 3.8e-06   (vs fp16-input ref)
    ^ same kernel vs fp32 ref        max rel err = 1.5e-02   (fp16 input rounding)
```

The fp16 row is the standard mixed-precision result and matches `../modern`'s
`wmma` kernel: accumulation is fp32, so the observed error is the fp16
*representation* error of the inputs (~1e-2 relative) and does not grow with K.
TF32 costs about the same accuracy for about half the speed of fp16 — it is
worth having when the fp16 dynamic range is a problem, and this folder makes it
reachable with `make run-tf32`.

For inference at these depths all three are fine: the fp32 and fp16 engines
emit the **same 32 greedy tokens**, and the TF32 engine agrees for 26 of them
before diverging, which is what randomly-initialised weights and a nearly
uniform output distribution predict.

---

## 5. The host is the bottleneck, and that is new

```
decode step, ctx=256, 4 layers

  eager (Python launches)                     0.767 ms      1304 tok/s
  the same 43 kernels from a CUDA graph       0.230 ms      4350 tok/s
  ../modern (C++ launches)                    0.315 ms
  ../toolkit (cuBLAS + CUDA graphs)           0.203 ms
```

A decode step is 43 kernel launches over 0.230 ms of GPU work. Launched from
Python, the same work takes 0.767 ms: **70% of the measured decode step is host
launch overhead**, around 19 µs of host time per launch against the ~3 µs a C++
launch costs. Direct confirmation: the host-side issue time for the loop
(0.819 ms, measured before any synchronisation) is *equal to or above* the
event-timed duration (0.799 ms), so the GPU is starved, not busy.

Note what this does to a headline number. The "KV cache vs full recompute"
comparison, which `../modern` reports as **11.5×**, comes out here as **2.1×** —
not because the KV cache works less well, but because at this model size both
sides are launch-bound and the ratio measures Python, not attention.

Three honest observations:

1. **The GPU-side work is competitive.** 0.230 ms against `../modern`'s 0.315
   ms and `../toolkit`'s 0.203 ms, using the same number of launches. The
   kernels are not the problem.
2. **Autotuning makes it worse.** Adding `@triton.autotune` to the GEMV kernel
   cut GPU decode time from 0.436 ms to 0.230 ms but *raised* the eager step
   from 0.62 ms to 0.77 ms, because the autotuner's cache lookup runs in Python
   on every launch and costs 6.2 µs of it (§2.1). Nearly halving the GPU work
   made the engine 24% slower.
3. **The fix is not a Triton fix.** CUDA graphs (which is what `../toolkit`
   does, and why it wins) or a fused launcher. This folder deliberately does
   *not* graph its `generate`, because `../modern` does not either, and the
   point is to compare kernel sets. The graph number is printed as a
   diagnostic, not used.

---

## 6. Compilation is not free

```
                                            cold cache    warm cache
  autotune + compile the prefill stack        19.9 s        5.9 s
  + the generation shapes (T=32, decode GEMVs, sampling)
                                               9.2 s        8.5 s
```

Compiled PTX is cached under `~/.triton` and survives across processes; **the
autotune sweep is not, and re-runs in every process.** So even a warm start
pays ~14 s before the first token, and every new *shape* — a different prompt
length, a different batch — triggers a fresh sweep at runtime.

`../modern` pays none of this: `nvcc` compiles ahead of time, and its kernels
are shape-agnostic at compile time because the tile is fixed. The trade is the
one in its Makefile — `-arch=compute_90 -code=compute_90` and a bet on the
driver's JIT, which exists precisely because a CUDA binary cannot target a GPU
newer than its toolkit. Triton simply compiles for the GPU in front of it.

This is the real deployment difference. For a serving system with a fixed set
of shapes it is a startup cost you pay once and forget. For anything with
variable shapes it is a latency cliff at runtime, and it is why production
Triton users pre-warm their caches.

---

## 7. Verification

`make test` runs 26 checks. Every reference is computed on the CPU in float64
and only then narrowed, which is what the C++ tests do with their `double`
accumulators, and the shapes are deliberately ragged (M=67, N=130, K=71;
T=70 against T_max=96; d_ff=300; vocab=1001) so that a kernel which only works
on nice multiples fails.

```
  matmul blocked (ragged)            1.5e-06     rmsnorm                  1.5e-07
  matmul blocked (B = [K, N])        1.5e-06     add_rmsnorm (residual)   0.0e+00
  matmul (aligned fast path)         7.4e-06     add_rmsnorm (normed)     1.6e-07
  gemv (decode path)                 1.2e-06     swiglu                   1.4e-07
  matmul on TF32 tensor cores        1.0e-02     qkv split + RoPE (q)     9.1e-07
  cast_to_half                       exact       ... -> k cache           7.7e-07
  hgemm fp16 tensor cores            3.8e-06     ... -> v cache           0.0e+00
  flash prefill (causal, GQA)        5.3e-07     embedding gather         0.0e+00
  flash prefill (pos0 = 20)          3.9e-07     merge_heads              0.0e+00
  flash prefill on TF32              1.3e-03     argmax_rows              exact
  flash decode (split-K merge)       9.2e-08     topk_softmax (k=8)       exact
                                                 topk_softmax (ties)      exact
  full forward vs torch reference    1.1e-06
  KV-cache decode == full prefill    4.9e-07
```

The last two are end to end and are the ones that catch wiring rather than
arithmetic. `full forward vs torch reference` runs the whole stack — three
layers, both fused add+norm boundaries, the head-slot layout, GQA, RoPE — and
compares the logits against a float64 torch implementation built from the same
weights. `KV-cache decode == full prefill` checks that prefilling 24 tokens and
then decoding a 25th gives the same logits as prefilling all 25 at once, which
is the property the entire cache design exists to have and the one that fails
silently if a position index is off by one.

`topk_softmax (ties)` is there because the selection algorithm orders by
(value descending, index ascending) and duplicated logits are the case that
breaks a naive threshold: a row of 64 logits with sixteen exact 1.0s must
return indices 0, 4, 8, … and not the same index eight times.

---

## 8. Reading order

1. `gemm.py` — the header comment is the clearest statement of what the
   compiler is doing on your behalf, and §2.1 above is the price.
2. `flash_attn.py` — the same online-softmax recurrence as
   `../modern/flash_attn.cu`, next to that file, is the sharpest way to see
   what changes: two `tl.dot`s where there were two hand-mapped scalar loops.
3. `norm.py` and `sampling.py` — the reduction and the barrier-free k-round
   selection; small files, and the ones where the deleted `common.cuh` shows.
4. §5 above, then `main.py`'s `_graph_time` — the bottleneck that the port
   introduces and that no kernel change can fix.

## 9. Summary

| | verdict |
|---|---|
| FlashAttention | **Triton wins, 3.4×**, because `tl.dot` reaches the tensor cores and `wmma` inside an online softmax is too hard to be worth writing |
| Bank conflicts, barriers, lane mappings | **inexpressible**, which removed the CUDA folders' worst bug by construction |
| Tile selection | **autotuned**, and it matters 8× — a hand-written kernel must pick one tile and be wrong at other precisions |
| fp16 / TF32 tensor cores | **a dtype and a string**, available at every shape, with no `tc_shapes_ok` guard and no silent fallback |
| Strict fp32 GEMM | **CUDA wins, 1.45×** — hand-written register blocking is still ahead of the FMA code Triton emits |
| Sub-block control | **not available**: warp specialisation and shared-memory merges become extra kernels and HBM traffic |
| Numerics | **a silent default** — `tl.dot` picks TF32 on fp32 operands unless told otherwise |
| Autotuning | **not free twice over**: dtype is not part of the config cache key (silent, ~1.2× here), and the lookup costs 6.2 µs on every launch |
| Decode latency | **the host**, at 70% of the step; the kernels are fine and the fix is CUDA graphs, not Triton |
| Deployment | **no ARCH flags, no JIT bet**, at the cost of ~14 s of autotune per process and a recompile per new shape |
