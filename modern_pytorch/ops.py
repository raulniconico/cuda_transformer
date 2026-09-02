# ops.py -- the counterpart of ../modern/kernels.cuh and ../modern_triton/
# kernels.py: one import surface holding every operation the model needs.
#
# There are no kernels here.  Every function below is the *shortest correct
# PyTorch expression* of a kernel that ../modern writes out by hand, and the
# comment on each one names the kernel it replaces and says what happened to
# it: which library call it became, what fusion was lost on the way, and where
# the loss is recovered (autocast, SDPA's backend picker, or torch.compile).
#
# Everything is written as a free function with full type annotations, because
# every one of them has to survive `torch.jit.script` -- TorchScript compiles
# called functions recursively, so an untyped helper anywhere in the call graph
# fails the whole module.  That constraint, not style, is why there are no
# *args, no dicts of tensors and no dataclasses below this line.
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# norm.cu :: rmsnorm_kernel
#
#   y = x * rsqrt(mean(x^2) + eps) * w
#
# The hand-written kernel is one block per row: a warp-shuffle butterfly to sum
# the squares, one broadcast through shared memory, then a fused multiply on
# the way out -- one pass over the row, one kernel.  Here it is four ops, and
# eager PyTorch runs four kernels over the same row: pow, mean, rsqrt+mul, mul.
# torch.compile fuses them back into one; TorchScript does not (see
# TECHNICAL_REPORT.md section 4).
# ---------------------------------------------------------------------------
def rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    # float32 accumulation even when x is half: matches the C++ kernel, which
    # accumulates the sum of squares in `float` regardless of the I/O type.
    dt = x.dtype
    xf = x.float()
    scale = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (xf * scale).to(dt) * w


# ---------------------------------------------------------------------------
# norm.cu :: add_rmsnorm_kernel  (residual += x ; y = rmsnorm(residual) * w)
#
# The fused version exists because the residual stream is read once and written
# once by the add, and then read again by the norm -- three passes over B*T*d
# floats where one is enough.  In PyTorch the two are unfusable as written: the
# `residual` returned here is a real tensor that the next block will read.
# The add is done in place so at least the write lands in the caller's buffer,
# which is what makes CUDA-graph capture of the decode step possible.
# ---------------------------------------------------------------------------
def add_rmsnorm(residual: torch.Tensor, x: torch.Tensor, w: torch.Tensor,
                eps: float) -> torch.Tensor:
    residual.add_(x)
    return rmsnorm(residual, w, eps)


# ---------------------------------------------------------------------------
# attn_io.cu :: rope_kernel (as fused into qkv_rope_cache below)
#
# Rotary position embedding, rotate-half convention: the first half of the head
# dimension is paired with the second, and pair p at position m is rotated by
# m * theta^(-2p/D).
#
#   x0' = x0*cos - x1*sin
#   x1' = x1*cos + x0*sin
#
# ../modern computes cos/sin with __sincosf inside the kernel, because a table
# lookup would cost more memory traffic than the transcendental costs flops.
# Here the table is precomputed once at construction: two [max_seq, D/2] slabs,
# 128 KB at max_seq=512, read by an ordinary gather.  Neither choice is wrong;
# the CUDA one is only available if you are writing the kernel.
# ---------------------------------------------------------------------------
def rope(x: torch.Tensor, cos: torch.Tensor,
         sin: torch.Tensor) -> torch.Tensor:
    d = x.size(-1) // 2
    x0 = x[..., :d]
    x1 = x[..., d:]
    return torch.cat([x0 * cos - x1 * sin, x1 * cos + x0 * sin], dim=-1)


# ---------------------------------------------------------------------------
# attn_io.cu :: qkv_rope_cache_kernel -- ONE kernel in ../modern:
# split the fused QKV projection into Q, K and V, rotate Q and K, transpose
# [B,T,H,D] -> [B,H,T,D], and write K and V straight into the cache at their
# absolute positions.  Every one of those is a pure index computation, so
# fusing them means the projection output is read once and never written back.
#
# Here it is a view, three slices, two `rope` calls, two permutes and two
# slice-assignments into the cache.  The permutes are free (metadata), the
# cache writes are real copies, and `torch.cat` inside `rope` allocates -- so
# the one kernel became roughly nine.  This is the single largest structural
# loss in the folder, and it is the reason the decode step here issues more
# launches than ../modern's does (TECHNICAL_REPORT.md section 5).
#
# Returns q [B,H,T,D]; k and v are written into the caches in place.
# ---------------------------------------------------------------------------
def qkv_rope_cache(qkv: torch.Tensor, k_cache: torch.Tensor,
                   v_cache: torch.Tensor, n_heads: int, n_kv_heads: int,
                   head_dim: int, pos0: int, cos: torch.Tensor,
                   sin: torch.Tensor) -> torch.Tensor:
    B = qkv.size(0)
    T = qkv.size(1)
    H, Hkv, D = n_heads, n_kv_heads, head_dim
    q = qkv[:, :, :H * D].view(B, T, H, D).transpose(1, 2)
    k = qkv[:, :, H * D:(H + Hkv) * D].view(B, T, Hkv, D).transpose(1, 2)
    v = qkv[:, :, (H + Hkv) * D:].view(B, T, Hkv, D).transpose(1, 2)

    c = cos[pos0:pos0 + T].view(1, 1, T, D // 2)
    s = sin[pos0:pos0 + T].view(1, 1, T, D // 2)
    q = rope(q, c, s)
    k = rope(k, c, s)

    k_cache[:B, :, pos0:pos0 + T] = k
    v_cache[:B, :, pos0:pos0 + T] = v
    return q


# ---------------------------------------------------------------------------
# flash_attn.cu :: flash_attn_prefill_kernel / flash_decode_kernel
#
# 380 lines of online-softmax recurrence in ../modern, 294 in
# ../modern_triton -- and one call here.  `scaled_dot_product_attention`
# dispatches at run time between four backends (FlashAttention-2, a
# memory-efficient xformers-style kernel, cuDNN, and a materialising "math"
# fallback) on the dtype, the head dim, the mask, the alignment and -- this is
# the part worth measuring -- whether grouped-query attention was asked for.
#
# `enable_gqa=True` is the one-flag version of what ../modern gets for free by
# indexing `kv_head = head / (H / Hkv)` inside its kernel.  On this build it is
# only implemented by the backends that require fp16/bf16:
#
#   B=1 H=8 Hkv=2 T=1024 D=64, causal, peak allocation for the call
#     fp32, enable_gqa=True     no fused backend available -> math   114.0 MB
#     fp32, K/V expanded first  memory-efficient backend                2.0 MB
#     fp16, enable_gqa=True     FlashAttention-2                        1.0 MB
#
# So at fp32 the convenient flag costs 57x the memory of expanding K and V by
# hand first, because it silently falls back to the backend that materialises
# the whole [B,H,T,T] score matrix -- the thing FlashAttention exists to avoid.
# ../modern_triton pays neither: its fp32 kernel is a real flash kernel.
#
# Hence the branch below, which is this folder's one dispatch rule:
#   * prefill at fp32 -- expand K and V (a [B,H,ctx,D] copy, linear in ctx)
#     and let the memory-efficient kernel run, instead of a score matrix that
#     is quadratic in it;
#   * decode (T == 1) -- keep the flag: the score matrix is [B,H,1,ctx], a few
#     KB, so the math backend costs nothing and the K/V copy would cost more
#     than the attention;
#   * fp16 -- keep the flag: FlashAttention-2 implements GQA itself.
#
# pos0 > 0 (a prefill that extends a filled cache) needs an explicit mask:
# `is_causal=True` aligns the mask top-left when q and k have different
# lengths, which is the wrong diagonal for a continuation.
# ---------------------------------------------------------------------------
def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
              mask: Optional[torch.Tensor], causal: bool,
              n_rep: int) -> torch.Tensor:
    if n_rep > 1 and q.size(2) > 1 and q.dtype == torch.float32:
        k = k.repeat_interleave(n_rep, dim=1)
        v = v.repeat_interleave(n_rep, dim=1)
        n_rep = 1
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                                          is_causal=causal,
                                          enable_gqa=n_rep > 1)


def causal_mask(T: int, ctx: int, device: torch.device) -> torch.Tensor:
    """Boolean [T, ctx] mask for query t at absolute position ctx-T+t."""
    qpos = torch.arange(ctx - T, ctx, device=device).unsqueeze(1)
    kpos = torch.arange(ctx, device=device).unsqueeze(0)
    return kpos <= qpos


# ---------------------------------------------------------------------------
# swiglu.cu :: swiglu_kernel -- in[rows, 2*d_ff] = [gate | up], out = silu(gate)
# * up.  The fused kernel reads 2*d_ff floats and writes d_ff; here `F.silu`
# writes a d_ff temporary that the multiply immediately reads back, so the
# traffic is 4/3 of the kernel's.  torch.compile removes the temporary.
# ---------------------------------------------------------------------------
def swiglu(gate_up: torch.Tensor) -> torch.Tensor:
    d = gate_up.size(-1) // 2
    return F.silu(gate_up[..., :d]) * gate_up[..., d:]


# ---------------------------------------------------------------------------
# embed.cu :: embedding_kernel and merge_heads_kernel.
#
# The gather is a real kernel in both worlds.  merge_heads -- [B,H,T,D] ->
# [B,T,H*D] -- is a pure permutation that ../modern writes as a coalesced copy
# kernel; `.transpose(1,2).reshape(...)` is the same copy, made by `reshape`
# refusing to view a non-contiguous tensor.  It is a copy either way: the next
# op is a GEMM and cuBLAS wants rows.
# ---------------------------------------------------------------------------
def embedding(ids: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    return F.embedding(ids, table)


def merge_heads(x: torch.Tensor) -> torch.Tensor:
    B = x.size(0)
    H = x.size(1)
    T = x.size(2)
    D = x.size(3)
    return x.transpose(1, 2).reshape(B, T, H * D)


# ---------------------------------------------------------------------------
# sampling.cu :: argmax_kernel and topk_softmax_kernel.
#
# ../modern runs both on the GPU so that a greedy step never copies a
# [vocab] row to the host: a block-wide argmax reduction, or an iterative
# selection of the top k followed by a softmax over just those k.  torch.topk
# is a real device-side selection too, so the only thing lost is that
# `topk_softmax` here returns the k probabilities and the caller draws --
# same protocol as ../modern_triton, so the sampled ids can be compared.
# ---------------------------------------------------------------------------
def argmax_rows(logits: torch.Tensor) -> torch.Tensor:
    return logits.argmax(-1)


def topk_softmax(logits: torch.Tensor, k: int,
                 temperature: float) -> Tuple[torch.Tensor, torch.Tensor]:
    vals, idx = torch.topk(logits, k, dim=-1)
    return torch.softmax(vals.float() / temperature, dim=-1), idx


__all__: List[str] = [
    "rmsnorm", "add_rmsnorm", "rope", "qkv_rope_cache", "attention",
    "causal_mask", "swiglu", "embedding", "merge_heads", "argmax_rows",
    "topk_softmax",
]
