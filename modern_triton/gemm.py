# gemm.py -- blocked matmul, skinny GEMV, and the tensor-core path, in Triton.
#
# This is the file where the difference between writing CUDA and writing Triton
# is largest, so it is worth stating up front.  ../modern/gemm.cu spends 130
# lines building a three-level blocking hierarchy by hand:
#
#     global memory --(BM x BK tiles)--> shared memory
#     shared memory --(TM, TN slivers)--> registers
#     registers     --(TM x TN outer product)--> accumulators
#
# with an explicit transposed staging of A to keep the shared reads
# bank-conflict-free, explicit `float4` vector loads, an explicit 16x16 thread
# grid inside the block, and explicit predication on the edges.
#
# In Triton *none of those exist as program text*.  You write the mathematical
# tiling -- "this program computes a BLOCK_M x BLOCK_N tile, stepping over K in
# chunks of BLOCK_K" -- with whole tiles as values, and the compiler decides
# the thread mapping, the shared-memory layout and swizzle, the vector width of
# every load, the register allocation of the accumulator, and the
# software-pipelining depth.  `num_warps` and `num_stages` are the only two
# knobs, and even they are chosen by the autotuner below rather than by you.
#
# What you give up is the ability to *make* a particular choice; what you get is
# that the choices track the shape and the architecture instead of being frozen
# at the values that were good on one GPU.  The BM=BN=128, BK=8, TM=TN=8
# configuration in gemm.cu is one point in this config space, hard-coded.
#
# References:
#   - Tillet, Kung & Cox, "Triton: An Intermediate Language and Compiler for
#     Tiled Neural Network Computations", MAPL 2019.
#   - OpenAI/Triton `06-fused-attention` and `03-matrix-multiplication`
#     tutorials (the group-ordered pid swizzle used below).
#   - Volkov & Demmel, SC'08, and NVIDIA CUTLASS "Efficient GEMM in CUDA" --
#     the hierarchy Triton is generating for you.
import torch
import triton
import triton.language as tl


# ===========================================================================
# _matmul_kernel -- C[M, N] = alpha * A[M, K] @ op(B) + bias
# ---------------------------------------------------------------------------
# B is addressed purely through strides, so one kernel serves both weight
# layouts without a second instantiation:
#
#   trans_b=True   B is [N, K]  (the nn.Linear layout every projection uses)
#                  -> stride_bn = K, stride_bk = 1
#   trans_b=False  B is [K, N]
#                  -> stride_bn = 1, stride_bk = N
#
# The CUDA version needs a `template <bool TRANS_B>` and two different
# shared-memory staging paths for this, because it has to know at compile time
# which axis is contiguous in order to issue the right `float4` loads.  Triton
# derives the vectorisation from the stride values itself, so the distinction
# collapses into two integer arguments.
#
# `GROUP_M` reorders the 1-D program id into a column-major-ish walk over the
# output tiles.  Consecutive programs then work on tiles that share the same A
# rows, so those rows are read once into L2 and reused, instead of the naive
# row-major walk that streams the whole of A per output row-block.  This is a
# pure scheduling trick with no analogue in the hand-written kernel, which
# takes whatever order the driver gives its blocks.
#
# `DTYPE` is carried into the kernel unused, purely to separate autotuner
# cache entries.  `triton.autotune` keys its "best config" cache on the
# *values* of the named arguments, and an operand's dtype is not one of them --
# so without this, an fp16 call inherits whatever config was tuned for the fp32
# call at the same M, N, K, which is a different problem (half the bytes per
# shared-memory tile, and the tensor cores instead of the FMA pipe).  They do
# not want the same tile: measured at 512^3 on this GPU the fp32 path picks
# BLOCK 128x128x32 / 8 warps and the fp16 path picks 32x64x32 / 4 warps, and
# running fp16 under the fp32 choice costs about 1.2x.  Modest here, unbounded
# in principle, and silent either way.  gemm.cu cannot make this mistake
# because its tile shape is a template parameter, so the two dtypes are
# different functions by construction.
#
# `PREC` controls what `tl.dot` does with fp32 inputs:
#   "ieee" -- real fp32 FMAs on the CUDA cores; bit-comparable with gemm.cu.
#   "tf32" -- round the inputs to 19-bit TF32 and use the tensor cores.
# fp16 inputs ignore it and always take the HMMA path.  That single string is
# the entire tensor-core story here; ../modern/gemm.cu needs a separate
# 90-line `wmma` kernel, its own fragment types, and a `tc_shapes_ok` guard
# because `wmma` cannot express a ragged tile.
# ===========================================================================
_MM_CONFIGS = [
    triton.Config({'BLOCK_M': 128, 'BLOCK_N': 128, 'BLOCK_K': 32, 'GROUP_M': 8},
                  num_stages=3, num_warps=8),
    triton.Config({'BLOCK_M': 128, 'BLOCK_N': 64, 'BLOCK_K': 32, 'GROUP_M': 8},
                  num_stages=4, num_warps=4),
    triton.Config({'BLOCK_M': 64, 'BLOCK_N': 128, 'BLOCK_K': 32, 'GROUP_M': 8},
                  num_stages=4, num_warps=4),
    triton.Config({'BLOCK_M': 64, 'BLOCK_N': 64, 'BLOCK_K': 32, 'GROUP_M': 8},
                  num_stages=4, num_warps=4),
    triton.Config({'BLOCK_M': 64, 'BLOCK_N': 64, 'BLOCK_K': 64, 'GROUP_M': 8},
                  num_stages=3, num_warps=4),
    triton.Config({'BLOCK_M': 128, 'BLOCK_N': 64, 'BLOCK_K': 64, 'GROUP_M': 8},
                  num_stages=3, num_warps=8),
    triton.Config({'BLOCK_M': 32, 'BLOCK_N': 64, 'BLOCK_K': 32, 'GROUP_M': 8},
                  num_stages=4, num_warps=4),
    triton.Config({'BLOCK_M': 16, 'BLOCK_N': 128, 'BLOCK_K': 64, 'GROUP_M': 4},
                  num_stages=4, num_warps=4),
    triton.Config({'BLOCK_M': 16, 'BLOCK_N': 64, 'BLOCK_K': 64, 'GROUP_M': 4},
                  num_stages=4, num_warps=4),
]


@triton.autotune(configs=_MM_CONFIGS, key=['M', 'N', 'K', 'PREC', 'DTYPE'])
@triton.jit
def _matmul_kernel(A, B, Bias, C,
                   M, N, K,
                   stride_am, stride_ak,
                   stride_bn, stride_bk,
                   stride_cm, stride_cn,
                   alpha,
                   HAS_BIAS: tl.constexpr, PREC: tl.constexpr,
                   DTYPE: tl.constexpr,
                   BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                   BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr):
    # ---- group-ordered tile id, for L2 reuse of the A rows ----
    pid = tl.program_id(0)
    n_m = tl.cdiv(M, BLOCK_M)
    n_n = tl.cdiv(N, BLOCK_N)
    per_group = GROUP_M * n_n
    group = pid // per_group
    first_m = group * GROUP_M
    group_m = min(n_m - first_m, GROUP_M)
    pid_m = first_m + ((pid % per_group) % group_m)
    pid_n = (pid % per_group) // group_m

    # The `% M` / `% N` wrap keeps the *loads* unmasked on the M and N axes
    # (an out-of-range row simply reads a valid row's data); the store below is
    # masked, so the wrapped garbage never lands anywhere.  This is cheaper
    # than a two-dimensional load mask on every k-step.
    offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)) % M
    offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)) % N
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = A + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = B + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, tl.cdiv(K, BLOCK_K)):
        k_left = K - k0 * BLOCK_K
        a = tl.load(a_ptrs, mask=offs_k[None, :] < k_left, other=0.0)
        b = tl.load(b_ptrs, mask=offs_k[:, None] < k_left, other=0.0)
        acc = tl.dot(a, b, acc, input_precision=PREC)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    out_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    out_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = acc * alpha
    if HAS_BIAS:
        acc += tl.load(Bias + out_n, mask=out_n < N, other=0.0)[None, :]
    tl.store(C + out_m[:, None] * stride_cm + out_n[None, :] * stride_cn, acc,
             mask=(out_m[:, None] < M) & (out_n[None, :] < N))


def sgemm(a, b, c, bias=None, trans_b=True, alpha=1.0, prec="ieee"):
    """C[M,N] = alpha * A[M,K] @ op(B) + bias.  a and b must share a dtype."""
    M, K = a.shape
    N = b.shape[0] if trans_b else b.shape[1]
    stride_bn, stride_bk = (b.stride(0), b.stride(1)) if trans_b else \
                           (b.stride(1), b.stride(0))
    grid = lambda meta: (triton.cdiv(M, meta['BLOCK_M']) *
                         triton.cdiv(N, meta['BLOCK_N']),)
    _matmul_kernel[grid](a, b, bias, c, M, N, K,
                         a.stride(0), a.stride(1), stride_bn, stride_bk,
                         c.stride(0), c.stride(1), alpha,
                         HAS_BIAS=bias is not None, PREC=prec,
                         DTYPE=str(a.dtype))
    return c


# ===========================================================================
# _gemv_kernel -- the skinny GEMM of autoregressive decoding
# ---------------------------------------------------------------------------
# At M = 1 (one token in flight) a 128x128 output tile has 127/128 of its
# accumulators idle, and the operation is not a matmul problem at all: it is
# streaming the weight matrix out of HBM at 2 flops per element.  The only
# thing that matters is that W is read once, coalesced.
#
# Structure: one program per (row m, block of BLOCK_N output columns), walking
# K in chunks of BLOCK_K.  W is [N, K], so each of the BLOCK_N rows of the
# loaded [BLOCK_N, BLOCK_K] tile is contiguous, and the reduction is
# `tl.sum(..., axis=1)`.
#
# This deliberately does *not* use `tl.dot`: with M = 1 there is no matrix to
# feed the tensor cores, and the broadcast-multiply-reduce form generates
# exactly the streaming load pattern wanted.  It is also why the kernel accepts
# fp16 weights without an fp16 code path -- `tl.load` of a half tensor
# followed by `.to(tl.float32)` is a free conversion in the load pipeline, and
# the accumulation stays fp32.
#
# `launch_linear`'s crossover at M <= 8 is inherited from ../modern/gemm.cu so
# that the two engines take the same path on the same shapes.
# ===========================================================================
# Ten configs, not the 48 of the full cross product: every extra config is a
# compile and a timing run on the first call at a new shape, and the sweep
# above found the winners clustered at a deep K tile (128-256) with a narrow N
# tile.  Autotuning is not free -- see the `jit` lines main.py prints.
_GEMV_CONFIGS = [
    triton.Config({'BLOCK_N': 32, 'BLOCK_K': 128}, num_warps=4),
    triton.Config({'BLOCK_N': 32, 'BLOCK_K': 128}, num_warps=8),
    triton.Config({'BLOCK_N': 64, 'BLOCK_K': 128}, num_warps=4),
    triton.Config({'BLOCK_N': 64, 'BLOCK_K': 128}, num_warps=8),
    triton.Config({'BLOCK_N': 16, 'BLOCK_K': 256}, num_warps=4),
    triton.Config({'BLOCK_N': 32, 'BLOCK_K': 256}, num_warps=8),
    triton.Config({'BLOCK_N': 64, 'BLOCK_K': 64}, num_warps=4),
    triton.Config({'BLOCK_N': 128, 'BLOCK_K': 64}, num_warps=4),
    triton.Config({'BLOCK_N': 128, 'BLOCK_K': 128}, num_warps=8),
    triton.Config({'BLOCK_N': 16, 'BLOCK_K': 128}, num_warps=4),
]


@triton.autotune(configs=_GEMV_CONFIGS, key=['N', 'K', 'DTYPE'])
@triton.jit
def _gemv_kernel(A, B, Bias, C, M, N, K,
                 stride_am, stride_bn, stride_cm,
                 HAS_BIAS: tl.constexpr, DTYPE: tl.constexpr,
                 BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_n = tl.program_id(0)
    m = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    n_mask = offs_n < N

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    a_ptr = A + m * stride_am
    b_ptr = B + offs_n[:, None] * stride_bn
    for k0 in range(0, tl.cdiv(K, BLOCK_K)):
        k = k0 * BLOCK_K + offs_k
        k_mask = k < K
        a = tl.load(a_ptr + k, mask=k_mask, other=0.0).to(tl.float32)
        b = tl.load(b_ptr + k[None, :], mask=n_mask[:, None] & k_mask[None, :],
                    other=0.0).to(tl.float32)
        acc += tl.sum(b * a[None, :], axis=1)

    if HAS_BIAS:
        acc += tl.load(Bias + offs_n, mask=n_mask, other=0.0)
    tl.store(C + m * stride_cm + offs_n, acc, mask=n_mask)


def gemv(a, b, c, bias=None):
    """C[M,N] = A[M,K] @ B[N,K]^T + bias, for small M.

    Autotuned over the tile and the warp count because this is the kernel the
    decode step is made of, and the best shape swings by 2.5x across the four
    projection shapes in one layer -- the LM head (N=8192, K=512) wants a
    narrow N tile and a deep K tile, the down projection (N=512, K=1376) the
    reverse.  A single hand-picked tile, which is what ../modern/gemm.cu has
    to commit to, is leaving most of that on the table.
    """
    M, K = a.shape
    N = b.shape[0]
    grid = lambda meta: (triton.cdiv(N, meta['BLOCK_N']), M)
    _gemv_kernel[grid](a, b, bias, c, M, N, K, a.stride(0), b.stride(0),
                       c.stride(0), HAS_BIAS=bias is not None,
                       DTYPE=str(b.dtype))
    return c


def linear(x, w, out, bias=None):
    """y[rows, out_f] = x[rows, in_f] @ w[out_f, in_f]^T -- dispatching to the
    GEMV kernel for decode-shaped calls and the blocked matmul otherwise."""
    return gemv(x, w, out, bias) if x.shape[0] <= 8 else \
        sgemm(x, w, out, bias, trans_b=True)


# ===========================================================================
# _cast_kernel -- fp32 -> fp16 narrowing for the tensor-core path.
# One line of Triton against a grid-stride CUDA kernel; kept as a named kernel
# rather than `tensor.half()` so that every arithmetic operation in this engine
# is still one this folder compiled itself.
# ===========================================================================
@triton.jit
def _cast_kernel(src, dst, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    tl.store(dst + offs, tl.load(src + offs, mask=mask).to(tl.float16), mask=mask)


def cast_to_half(src, dst):
    n = src.numel()
    BLOCK = 1024
    _cast_kernel[(triton.cdiv(n, BLOCK),)](src, dst, n, BLOCK=BLOCK)
    return dst
