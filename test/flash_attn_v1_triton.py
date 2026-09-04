# flash_attn_v1_triton.py -- minimal FlashAttention-1 forward pass in Triton.
#
# This is Algorithm 1 of Dao et al., "FlashAttention: Fast and Memory-Efficient
# Exact Attention with IO-Awareness" (arXiv:2205.14135), written as literally
# as Triton allows.  It is a teaching implementation: forward only, no
# backward, no dropout, no autotuning.
#
# The recurrence.  For one query row, after seeing key blocks 1..j the kernel
# holds the running maximum m, the running normaliser l, and the *already
# normalised* output row O = softmax(prefix) @ V.  On the next block, with
# local max m~ and P = exp(S - m~), l~ = sum(P):
#
#     m_new = max(m, m~)
#     l_new = e^(m - m_new) * l  +  e^(m~ - m_new) * l~
#     O_new = ( l * e^(m - m_new) * O  +  e^(m~ - m_new) * P @ V ) / l_new
#
# which is exact: rescaling by the old l undoes the previous normalisation,
# and dividing by l_new reapplies it.  The S matrix is never materialised, so
# memory is O(N) instead of O(N^2).
#
# What makes this *version 1* and not version 2 -- both points come straight
# from the paper's Algorithm 1 and are the two things FlashAttention-2
# (arXiv:2307.08691) changed:
#
#   1. The outer loop runs over K/V blocks and the *inner* loop over Q blocks.
#      Consequently O, l and m live in HBM and are read-modify-written on every
#      outer iteration -- the traffic FA2 removes by flipping the loops so each
#      query block is finished in registers by a single program.
#   2. The output is divided by l_new inside the loop, so a full division and
#      a rescale of the accumulator happen per block.  FA2 keeps O unnormalised
#      and divides once at the end.
#
# The flipped loop order is also why the grid here is only (batch * heads):
# with the query blocks in the inner loop they must be visited sequentially by
# one program, since every outer iteration updates all of them.  That is the
# occupancy problem FA2 exists to fix, and it is visible in the benchmark at
# the bottom of this file.
import math

import torch
import triton
import triton.language as tl


@triton.jit
def _flash_attn_v1_fwd(
    Q, K, V, O, L, M,           # [B*H, N, D] and [B*H, N] statistics
    scale,
    N, n_q_blocks, n_kv_blocks,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,      # rows of Q per inner-loop step (Br)
    BLOCK_N: tl.constexpr,      # rows of K/V per outer-loop step (Bc)
    CAUSAL: tl.constexpr,
    PRECISION: tl.constexpr,    # "ieee" for fp32 inputs, "tf32" otherwise
):
    # One program per (batch, head).  The outer loop over K/V blocks has to be
    # sequential: every iteration read-modify-writes O, l and m for *all* query
    # blocks, so two K/V blocks in flight at once would race on that state.
    bh = tl.program_id(0)

    qkv_base = bh.to(tl.int64) * N * D
    lm_base = bh.to(tl.int64) * N

    offs_d = tl.arange(0, D)

    # --- outer loop over K/V blocks ---------------------------------------
    for j in range(0, n_kv_blocks):
        offs_n = j * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N

        # load K_j, V_j once and keep them for the whole inner loop
        kv_ptr = qkv_base + offs_n[:, None] * D + offs_d[None, :]
        k = tl.load(K + kv_ptr, mask=mask_n[:, None], other=0.0)   # [BLOCK_N, D]
        v = tl.load(V + kv_ptr, mask=mask_n[:, None], other=0.0)   # [BLOCK_N, D]

        # --- inner loop over query blocks ---------------------------------
        for i in range(0, n_q_blocks):
            offs_m = i * BLOCK_M + tl.arange(0, BLOCK_M)
            mask_m = offs_m < N

            q_ptr = qkv_base + offs_m[:, None] * D + offs_d[None, :]
            q = tl.load(Q + q_ptr, mask=mask_m[:, None], other=0.0)  # [BLOCK_M, D]

            # S_ij = Q_i K_j^T / sqrt(D)
            s = tl.dot(q, tl.trans(k), input_precision=PRECISION) * scale
            valid = mask_n[None, :]
            if CAUSAL:
                valid = valid & (offs_m[:, None] >= offs_n[None, :])
            s = tl.where(valid, s, float("-inf"))

            # block-local softmax statistics
            m_tilde = tl.max(s, 1)                                   # [BLOCK_M]
            p = tl.exp(s - m_tilde[:, None])
            p = tl.where(valid, p, 0.0)                              # all-masked row
            l_tilde = tl.sum(p, 1)

            # previous running statistics, read back from HBM (the FA1 cost)
            m_prev = tl.load(M + lm_base + offs_m, mask=mask_m, other=float("-inf"))
            l_prev = tl.load(L + lm_base + offs_m, mask=mask_m, other=0.0)
            o_prev = tl.load(O + q_ptr, mask=mask_m[:, None], other=0.0)

            m_new = tl.maximum(m_prev, m_tilde)
            alpha = tl.exp(m_prev - m_new)      # 0 on the first block (m_prev=-inf)
            beta = tl.exp(m_tilde - m_new)
            l_new = alpha * l_prev + beta * l_tilde

            # rescale-and-normalise, exactly as in Algorithm 1 line 15
            pv = tl.dot(p.to(v.dtype), v, input_precision=PRECISION)  # [BLOCK_M, D]
            safe = l_new > 0.0
            inv_l = tl.where(safe, 1.0 / tl.where(safe, l_new, 1.0), 0.0)
            o_new = (l_prev * alpha)[:, None] * o_prev + beta[:, None] * pv
            o_new = o_new * inv_l[:, None]

            tl.store(O + q_ptr, o_new, mask=mask_m[:, None])
            tl.store(L + lm_base + offs_m, l_new, mask=mask_m)
            tl.store(M + lm_base + offs_m, m_new, mask=mask_m)


def flash_attn_v1(q, k, v, causal=False, BLOCK_M=64, BLOCK_N=64):
    """FlashAttention-1 forward.  q, k, v: [B, H, N, D] contiguous, D a power
    of two in [16, 128].  Returns [B, H, N, D] in the input dtype."""
    assert q.shape == k.shape == v.shape and q.is_cuda
    assert q.is_contiguous() and k.is_contiguous() and v.is_contiguous()
    B, H, N, D = q.shape
    assert D >= 16 and (D & (D - 1)) == 0, "D must be a power of two >= 16"

    q_, k_, v_ = (x.view(B * H, N, D) for x in (q, k, v))
    # O, l and m are HBM-resident state, per Algorithm 1 lines 2-3.
    o = torch.zeros((B * H, N, D), device=q.device, dtype=torch.float32)
    l = torch.zeros((B * H, N), device=q.device, dtype=torch.float32)
    m = torch.full((B * H, N), float("-inf"), device=q.device, dtype=torch.float32)

    n_q_blocks = triton.cdiv(N, BLOCK_M)
    n_kv_blocks = triton.cdiv(N, BLOCK_N)

    # The K/V tiles are what Triton pipelines across the outer loop, so each
    # stage costs another copy of them in shared memory; drop to one stage when
    # two would not fit.
    stage_bytes = 2 * BLOCK_N * D * q.element_size()
    smem = torch.cuda.get_device_properties(q.device).shared_memory_per_block_optin
    num_stages = 2 if 2 * stage_bytes <= smem else 1

    grid = (B * H,)
    _flash_attn_v1_fwd[grid](
        q_, k_, v_, o, l, m,
        1.0 / math.sqrt(D),
        N, n_q_blocks, n_kv_blocks,
        D=D, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, CAUSAL=causal,
        # tl.dot on fp32 inputs would silently drop to TF32 (~1e-3 error).
        PRECISION="ieee" if q.dtype is torch.float32 else "tf32",
        num_warps=4, num_stages=num_stages,
    )
    return o.view(B, H, N, D).to(q.dtype)


# ---------------------------------------------------------------------------
# reference + test
# ---------------------------------------------------------------------------
def attention_reference(q, k, v, causal=False):
    s = (q.float() @ k.float().transpose(-1, -2)) / math.sqrt(q.shape[-1])
    if causal:
        n = q.shape[-2]
        mask = torch.ones(n, n, device=q.device, dtype=torch.bool).tril()
        s = s.masked_fill(~mask, float("-inf"))
    return torch.softmax(s, dim=-1) @ v.float()


def _check(B, H, N, D, dtype, causal):
    torch.manual_seed(0)
    q, k, v = (torch.randn(B, H, N, D, device="cuda", dtype=dtype) for _ in range(3))
    out = flash_attn_v1(q, k, v, causal=causal).float()
    ref = attention_reference(q, k, v, causal=causal)
    err = (out - ref).abs().max().item()
    tol = 2e-2 if dtype is torch.float16 else 1e-4
    status = "ok  " if err <= tol else "FAIL"
    print(f"  [{status}] B={B} H={H} N={N:5d} D={D:3d} {str(dtype):14s} "
          f"causal={int(causal)}  max|err|={err:.3e}")
    return err <= tol


def main():
    print("correctness")
    ok = True
    for dtype in (torch.float16, torch.float32):
        for causal in (False, True):
            for (B, H, N, D) in [(1, 1, 64, 64), (2, 4, 128, 64),
                                 (1, 2, 300, 32), (2, 2, 512, 128)]:
                ok &= _check(B, H, N, D, dtype, causal)
    print("all passed" if ok else "FAILURES")

    print("\ntiming  (B=4 H=8 D=64 fp16, non-causal)")
    for N in (512, 1024, 2048):
        q, k, v = (torch.randn(4, 8, N, 64, device="cuda", dtype=torch.float16)
                   for _ in range(3))
        t_fa = triton.testing.do_bench(lambda: flash_attn_v1(q, k, v))
        t_sdpa = triton.testing.do_bench(
            lambda: torch.nn.functional.scaled_dot_product_attention(q, k, v))
        print(f"  N={N:5d}   flash-v1 {t_fa:7.3f} ms   torch sdpa {t_sdpa:7.3f} ms")


if __name__ == "__main__":
    main()
