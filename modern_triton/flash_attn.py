# flash_attn.py -- FlashAttention-style fused attention: prefill and decode.
import torch
import triton
import triton.language as tl

# ===========================================================================
#                      The online-softmax recurrence
# ---------------------------------------------------------------------------
# Standard attention computes S = QK^T/sqrt(D), materialises it, softmaxes it,
# then multiplies by V.  Its cost is O(T^2) *memory*, and at realistic T the
# operation is bound by writing and re-reading S from HBM, not by the two
# matrix products.
#
# FlashAttention removes S entirely by streaming over the keys and keeping a
# *running* softmax.  For a query row, after tiles 1..i the kernel holds only:
#
#     m_i = max over the scores seen so far
#     l_i = sum of exp(score - m_i) over the scores seen so far
#     o_i = sum of exp(score - m_i) * v      (an unnormalised D-vector)
#
# On a new tile with local max m' and weights p_j = exp(s_j - m_new), where
# m_new = max(m_i, m'):
#
#     alpha   = exp(m_i - m_new)                   (correction factor)
#     l_{i+1} = alpha * l_i + sum_j p_j
#     o_{i+1} = alpha * o_i + sum_j p_j v_j
#
# and the answer is o_T / l_T.  Every partial state is exactly the softmax of
# the prefix seen so far, so one pass over K and V suffices: the identity that
# makes this exact is the shift-invariance of softmax, applied incrementally
# (Milakov & Gimelshein's *online* normaliser).
#
# Consequences: attention memory becomes O(T) instead of O(T^2); HBM traffic
# drops from O(T^2) to O(T*D) per head; and QK^T, the softmax and PV fuse into
# one kernel.  Numerically it is *more* stable than the 3-pass version, not
# less: every exponent is taken relative to a running maximum.
#
# References:
#   - Dao, Fu, Ermon, Rudra, Re, "FlashAttention", NeurIPS 2022,
#     arXiv:2205.14135; Dao, "FlashAttention-2", arXiv:2307.08691.
#   - Milakov & Gimelshein, "Online normalizer calculation for softmax",
#     arXiv:1805.02867.
#   - Rabe & Staats, "Self-attention Does Not Need O(n^2) Memory",
#     arXiv:2112.05682.
#
# --- what Triton changes -------------------------------------------------
# ../modern/flash_attn.cu assigns **one warp per query row** and then hand-maps
# the parallelism twice inside the inner loop: lane j scores key j (so the tile
# max and tile sum are warp-shuffle reductions), and then, for the output
# accumulation, the mapping flips so that lane i owns head dimensions
# i, i+32, ... (so the reads of Vs[j][d] are stride-1 across lanes).  Both
# products are written as explicit scalar FMA loops.
#
# Here both products are `tl.dot` on tiles, which means both run on the tensor
# cores instead of the FMA pipe, and the lane mapping is the compiler's
# problem.  That difference erases the single worst bug in the CUDA version's
# history: its K tile is declared with a stride of D + 1 because at stride D
# every lane of the scoring loop lands in the same shared-memory bank, a 32-way
# conflict that made the kernel 3.1x slower.  A Triton program cannot express
# that bug -- it never names a shared-memory address -- and it cannot express
# the fix either.
# ===========================================================================

# Masked-out scores are filled with a large *finite* negative number rather
# than -inf.  With -inf a fully masked tile gives m_new = -inf and then
# exp(m_i - m_new) = exp(-inf + inf) = NaN.  The running max starts at -inf
# (correct: exp(-inf - finite) = 0 on the first tile), and every probability is
# separately forced to zero where the mask says so, so a row that sees no legal
# key at all ends with l = 0 and is handled by the guarded division.
NEG = tl.constexpr(-1.0e30)


# The prefill kernel is autotuned over its tile shape and its warp count.
# That is not a nicety: measured at T=1024, D=64 on this GPU, the fp32/"ieee"
# path runs at 3.89 ms with BLOCK_M=BLOCK_N=64 / 4 warps and at 0.44 ms with
# BLOCK_M=32 -- 8.7x -- while the "tf32" path prefers the *first* of those and
# loses 12% on the second.  There is no single good tile here; the right tile
# depends on the precision, the head dimension and the GPU, which is exactly
# the case autotuning exists for.  ../modern/flash_attn.cu hard-codes
# WARPS=4, BC=32 and cannot do this without a template explosion.
_ATTN_CONFIGS = [
    triton.Config({'BLOCK_M': 64, 'BLOCK_N': 64}, num_warps=4, num_stages=2),
    triton.Config({'BLOCK_M': 32, 'BLOCK_N': 64}, num_warps=4, num_stages=2),
    triton.Config({'BLOCK_M': 64, 'BLOCK_N': 32}, num_warps=4, num_stages=2),
    triton.Config({'BLOCK_M': 32, 'BLOCK_N': 32}, num_warps=4, num_stages=2),
    triton.Config({'BLOCK_M': 64, 'BLOCK_N': 64}, num_warps=8, num_stages=3),
    triton.Config({'BLOCK_M': 128, 'BLOCK_N': 64}, num_warps=8, num_stages=2),
    triton.Config({'BLOCK_M': 128, 'BLOCK_N': 32}, num_warps=4, num_stages=3),
    triton.Config({'BLOCK_M': 16, 'BLOCK_N': 64}, num_warps=4, num_stages=2),
]


@triton.autotune(configs=_ATTN_CONFIGS, key=['T', 'D', 'PREC'])
@triton.jit
def _flash_prefill_kernel(Q, K, V, Out, H, Hkv, T, T_max, D, pos0, scale,
                          PREC: tl.constexpr, BLOCK_D: tl.constexpr,
                          BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    start_m = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // H
    h = bh % H
    hkv = h // (H // Hkv)                     # GQA: several q heads, one kv head

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d < D
    m_mask = offs_m < T

    q_base = Q + ((b * H + h) * T).to(tl.int64) * D
    q = tl.load(q_base + offs_m[:, None].to(tl.int64) * D + offs_d[None, :],
                mask=m_mask[:, None] & d_mask[None, :], other=0.0)

    k_base = K + ((b * Hkv + hkv) * T_max).to(tl.int64) * D
    v_base = V + ((b * Hkv + hkv) * T_max).to(tl.int64) * D

    m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)

    q_pos = pos0 + offs_m
    ctx = pos0 + T
    # Causal masking is two-level, exactly as in the CUDA kernel: whole KV
    # tiles past this program's last query are never loaded (the loop bound),
    # and inside the boundary tile individual keys are masked.
    last_q = pos0 + min(start_m * BLOCK_M + BLOCK_M - 1, T - 1)
    kv_end = min(ctx, last_q + 1)

    for kv0 in range(0, kv_end, BLOCK_N):
        kpos = kv0 + offs_n
        n_mask = kpos < kv_end
        k = tl.load(k_base + kpos[:, None].to(tl.int64) * D + offs_d[None, :],
                    mask=n_mask[:, None] & d_mask[None, :], other=0.0)
        v = tl.load(v_base + kpos[:, None].to(tl.int64) * D + offs_d[None, :],
                    mask=n_mask[:, None] & d_mask[None, :], other=0.0)

        s = tl.dot(q, tl.trans(k), input_precision=PREC) * scale
        keep = (kpos[None, :] <= q_pos[:, None]) & n_mask[None, :]
        s = tl.where(keep, s, NEG)

        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.exp(m_i - m_new)
        p = tl.where(keep, tl.exp(s - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v,
                                            input_precision=PREC)
        m_i = m_new

    acc = acc / tl.where(l_i > 0.0, l_i, 1.0)[:, None]
    o_base = Out + ((b * H + h) * T).to(tl.int64) * D
    tl.store(o_base + offs_m[:, None].to(tl.int64) * D + offs_d[None, :], acc,
             mask=m_mask[:, None] & d_mask[None, :])


def flash_prefill(q, k_cache, v_cache, out, B, H, Hkv, T, T_max, D, pos0,
                  prec="ieee"):
    """Causal, grouped-query FlashAttention over the KV cache.

    `prec` selects what tl.dot does with the fp32 operands: "ieee" for real
    fp32 FMAs, matching ../modern/flash_attn.cu bit for bit, or "tf32" to run
    both products on the tensor cores.  It is spelled out rather than left at
    Triton's default because the default is "tf32", and a 19-bit mantissa
    inside attention is a numerical decision, not a scheduling one -- see
    TECHNICAL_REPORT.md 4.
    """
    BLOCK_D = max(16, triton.next_power_of_2(D))
    grid = lambda meta: (triton.cdiv(T, meta['BLOCK_M']), B * H)
    _flash_prefill_kernel[grid](
        q, k_cache, v_cache, out, H, Hkv, T, T_max, D, pos0, D ** -0.5,
        PREC=prec, BLOCK_D=BLOCK_D)
    return out


# ===========================================================================
# Flash-Decoding: split the *keys* across programs
# ---------------------------------------------------------------------------
# Decoding attends *one* query against the whole cache.  The prefill kernel
# would waste 63/64 of a BLOCK_M tile here, and the operation is a pure
# streaming read of the KV cache -- about 2 * Hkv * ctx * D * 4 bytes per layer
# per step, at 4 flops per byte.  There is also almost no parallelism in it:
# B*H is 8 here, against 26 SMs.
#
# So the keys are split.  Program (split, b*h) runs the same online-softmax
# recurrence over its own contiguous slice of the cache and publishes its
# partial (m, l, acc); a second kernel merges the SPLITS partials with the very
# same rescaling identity that combines two tiles inside one program:
#
#     M = max_s m_s ,   L = sum_s exp(m_s - M) l_s ,
#     o = sum_s exp(m_s - M) o_s / L
#
# which is exact, not an approximation.  This is split-K applied to attention,
# and it is what keeps decode from being latency-bound at long context.
#
# The CUDA version does the same split across the 8 *warps of one block*, which
# lets it merge in shared memory and stay in one launch.  Triton has no
# intra-block cross-program communication to offer, so the split becomes a
# grid dimension and the merge becomes a second kernel over a small scratch
# tensor -- 3 extra floats-per-(head, split) of HBM traffic, against a launch
# that can now fill the whole GPU.  It is the clearest instance in this folder
# of Triton's one real restriction: the unit of programming is the block, and
# anything finer or coarser has to be expressed as more blocks.
#
# Reference: Dao et al., "Flash-Decoding for long-context inference" (2023),
# https://crfm.stanford.edu/2023/10/12/flashdecoding.html
# ===========================================================================
@triton.jit
def _flash_decode_partial(Q, K, V, PartM, PartL, PartAcc,
                          H, Hkv, ctx, T_max, D, scale,
                          SPLITS: tl.constexpr, BLOCK_N: tl.constexpr,
                          BLOCK_D: tl.constexpr):
    split = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // H
    h = bh % H
    hkv = h // (H // Hkv)

    offs_d = tl.arange(0, BLOCK_D)
    offs_n = tl.arange(0, BLOCK_N)
    d_mask = offs_d < D

    q = tl.load(Q + bh.to(tl.int64) * D + offs_d, mask=d_mask, other=0.0)

    k_base = K + ((b * Hkv + hkv) * T_max).to(tl.int64) * D
    v_base = V + ((b * Hkv + hkv) * T_max).to(tl.int64) * D

    per = tl.cdiv(ctx, SPLITS)
    lo = split * per
    hi = min(lo + per, ctx)

    m_i = float("-inf")
    l_i = 0.0
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

    for kv0 in range(lo, hi, BLOCK_N):
        kpos = kv0 + offs_n
        n_mask = kpos < hi
        k = tl.load(k_base + kpos[:, None].to(tl.int64) * D + offs_d[None, :],
                    mask=n_mask[:, None] & d_mask[None, :], other=0.0)
        v = tl.load(v_base + kpos[:, None].to(tl.int64) * D + offs_d[None, :],
                    mask=n_mask[:, None] & d_mask[None, :], other=0.0)
        # one query: a matrix-vector product, not a matmul -- broadcast and
        # reduce rather than tl.dot, which would need a 16-row operand.
        s = tl.sum(k * q[None, :], axis=1) * scale
        s = tl.where(n_mask, s, NEG)

        m_new = tl.maximum(m_i, tl.max(s, axis=0))
        alpha = tl.exp(m_i - m_new)
        p = tl.where(n_mask, tl.exp(s - m_new), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        m_i = m_new

    o = bh * SPLITS + split
    tl.store(PartM + o, m_i)
    tl.store(PartL + o, l_i)
    tl.store(PartAcc + o.to(tl.int64) * D + offs_d, acc, mask=d_mask)


@triton.jit
def _flash_decode_combine(PartM, PartL, PartAcc, Out, D,
                          SPLITS: tl.constexpr, BLOCK_D: tl.constexpr):
    bh = tl.program_id(0)
    offs_d = tl.arange(0, BLOCK_D)
    offs_s = tl.arange(0, SPLITS)
    d_mask = offs_d < D

    m = tl.load(PartM + bh * SPLITS + offs_s)
    l = tl.load(PartL + bh * SPLITS + offs_s)
    M = tl.max(m, axis=0)
    w = tl.where(m > float("-inf"), tl.exp(m - M), 0.0)     # rescaling weights
    L = tl.sum(w * l, axis=0)

    a = tl.load(PartAcc + (bh * SPLITS + offs_s)[:, None].to(tl.int64) * D +
                offs_d[None, :], mask=d_mask[None, :], other=0.0)
    o = tl.sum(w[:, None] * a, axis=0) / tl.where(L > 0.0, L, 1.0)
    tl.store(Out + bh.to(tl.int64) * D + offs_d, o, mask=d_mask)


def flash_decode(q, k_cache, v_cache, out, B, H, Hkv, ctx, T_max, D,
                 scratch=None):
    SPLITS, BLOCK_N = 8, 64
    BLOCK_D = max(16, triton.next_power_of_2(D))
    n = B * H * SPLITS
    if scratch is None:
        dev = q.device
        scratch = (torch.empty(n, device=dev), torch.empty(n, device=dev),
                   torch.empty(n * D, device=dev))
    pm, pl, pa = scratch
    _flash_decode_partial[(SPLITS, B * H)](
        q, k_cache, v_cache, pm, pl, pa, H, Hkv, ctx, T_max, D, D ** -0.5,
        SPLITS=SPLITS, BLOCK_N=BLOCK_N, BLOCK_D=BLOCK_D, num_warps=4)
    _flash_decode_combine[(B * H,)](pm, pl, pa, out, D, SPLITS=SPLITS,
                                    BLOCK_D=BLOCK_D, num_warps=2)
    return out
