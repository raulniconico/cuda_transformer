# kernels.py -- launcher API for the Triton Transformer.
#
# The counterpart of ../modern/kernels.cuh: one import surface for the whole
# kernel set, with each launcher documented at the point of definition in its
# own module.  Every function here is backed by a Triton kernel compiled from
# this folder -- torch appears only as the allocator and the host-side tensor
# type, in exactly the role `cudaMalloc` plays in ../modern.  No torch
# operator computes any part of the model.
from gemm import sgemm, gemv, linear, cast_to_half            # noqa: F401
from norm import rmsnorm, add_rmsnorm                         # noqa: F401
from attn_io import qkv_rope_cache                            # noqa: F401
from flash_attn import flash_prefill, flash_decode            # noqa: F401
from swiglu import swiglu                                     # noqa: F401
from embed import embedding, merge_heads                      # noqa: F401
from sampling import argmax_rows, topk_softmax                # noqa: F401

__all__ = [
    # gemm.py -- C[M,N] = alpha * A[M,K] @ op(B) + bias, row-major.
    #   sgemm(a, b, c, bias, trans_b, alpha, prec)  blocked, autotuned matmul;
    #     trans_b=True reads B as [N, K] (the nn.Linear weight layout).
    #     fp16 operands take the tensor-core path automatically; `prec`
    #     chooses "ieee" or "tf32" for fp32 operands.
    #   gemv(a, b, c, bias)                         skinny GEMM for decoding.
    #   linear(x, w, out, bias)                     dispatches between them.
    #   cast_to_half(src, dst)                      fp32 -> fp16 narrowing.
    "sgemm", "gemv", "linear", "cast_to_half",
    # norm.py
    #   rmsnorm(x, w, y, eps)                       y = rmsnorm(x) * w
    #   add_rmsnorm(residual, x, w, y, eps)         residual += x ; y = norm(.)
    "rmsnorm", "add_rmsnorm",
    # attn_io.py -- fused QKV split + RoPE + KV-cache write, one kernel.
    "qkv_rope_cache",
    # flash_attn.py -- online-softmax attention; the score matrix is never
    # materialised.  q [B,H,T,D]; k/v are the cache [B,Hkv,T_max,D]; causal.
    "flash_prefill", "flash_decode",
    # swiglu.py -- in[rows, 2*d_ff] = [gate | up] -> out = silu(gate) * up
    "swiglu",
    # embed.py
    "embedding", "merge_heads",
    # sampling.py -- on-device greedy argmax and top-k + temperature.
    "argmax_rows", "topk_softmax",
]
