# embed.py -- token embedding lookup and the head-merge permutation.
import triton
import triton.language as tl


# ===========================================================================
# _embedding_kernel
# ---------------------------------------------------------------------------
# out[t, :] = table[ids[t], :] -- a coalesced gather, one program row per
# token with the block running along the model dimension.
#
# Unlike the 2017 model (../vanilla/embedding.cu) there is **no
# sqrt(d_model) scaling**: LLaMA-style models normalise the stream with
# RMSNorm at the top of every block, so the input scale is absorbed by the
# first norm's learned gain and the extra factor is redundant.  There is also
# nothing positional added here at all -- position enters only through RoPE
# inside attention.
#
# Reference: Touvron et al., "LLaMA", arXiv:2302.13971.
# ===========================================================================
@triton.jit
def _embedding_kernel(Ids, Table, Out, d_model, BLOCK: tl.constexpr):
    tok = tl.program_id(1)
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < d_model
    tid = tl.load(Ids + tok)
    v = tl.load(Table + tid.to(tl.int64) * d_model + offs, mask=mask, other=0.0)
    tl.store(Out + tok.to(tl.int64) * d_model + offs, v, mask=mask)


def embedding(ids, table, out, ntok, d_model):
    BLOCK = min(1024, max(32, triton.next_power_of_2(d_model)))
    _embedding_kernel[(triton.cdiv(d_model, BLOCK), ntok)](
        ids, table, out, d_model, BLOCK=BLOCK, num_warps=4)
    return out


# ===========================================================================
# _merge_heads_kernel
# ---------------------------------------------------------------------------
# [B, H, T, D] -> [B, T, H*D]: the inverse of the head split, needed because
# attention produces head-major output while the output projection consumes a
# [tokens, d_model] matrix.
#
# There is no matching *split* kernel in this implementation: the split is
# fused into `qkv_rope_cache` (see attn_io.py), which writes Q directly in
# head-major layout and K/V directly into the cache.  This one permutation is
# all that remains of what was two kernels plus a materialised transpose in the
# vanilla version.
#
# The block runs along D, the fastest axis of *both* layouts, so reads and
# writes are simultaneously coalesced and no shared-memory staging is needed --
# the classic escape from the strided side of a transpose.
# Reference: Ruetsch & Micikevicius, "Optimizing Matrix Transpose in CUDA"
# (NVIDIA, 2009).
# ===========================================================================
@triton.jit
def _merge_heads_kernel(In, Out, T, H, D, BLOCK: tl.constexpr):
    bh = tl.program_id(2)
    t = tl.program_id(1)
    b = bh // H
    h = bh % H
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < D
    v = tl.load(In + ((b * H + h) * T + t).to(tl.int64) * D + offs, mask=mask)
    tl.store(Out + ((b * T + t) * H + h).to(tl.int64) * D + offs, v, mask=mask)


def merge_heads(inp, out, B, T, H, D):
    BLOCK = min(1024, max(32, triton.next_power_of_2(D)))
    _merge_heads_kernel[(triton.cdiv(D, BLOCK), T, B * H)](
        inp, out, T, H, D, BLOCK=BLOCK, num_warps=4)
    return out
