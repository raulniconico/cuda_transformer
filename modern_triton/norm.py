# norm.py -- RMSNorm, plain and fused with the residual add.
import triton
import triton.language as tl


# ===========================================================================
# _rmsnorm_kernel<FUSE_RESIDUAL>
# ---------------------------------------------------------------------------
# Math (Zhang & Sennrich, "Root Mean Square Layer Normalization", NeurIPS 2019):
#
#     y_j = x_j / sqrt( (1/C) * sum_i x_i^2 + eps ) * w_j
#
# RMSNorm drops both the mean subtraction and the bias of LayerNorm.  The
# empirical finding of that paper is that re-centring contributes almost
# nothing -- the re-scaling does all the work -- so removing it costs no
# quality and saves one full reduction pass plus a tensor.  Every current LLM
# (LLaMA, Mistral, Qwen, Gemma) uses it.
#
# FUSE_RESIDUAL folds the residual stream update into the same kernel:
#
#     residual <- residual + x          (the "Add" of Add & Norm)
#     y        <- rmsnorm(residual) * w
#
# Every Transformer block does exactly this twice.  Unfused it costs two
# launches and moves the hidden state through HBM twice.  Fused, the row is
# read once and written twice.  This is the single most valuable "boring"
# fusion in an inference engine and is what vLLM ships as `fused_add_rms_norm`.
#
# --- what Triton changes -------------------------------------------------
# ../modern/norm.cu implements the row reduction with a two-stage block
# reduce: a butterfly `__shfl_xor_sync` inside each warp, the 32 warp results
# staged through shared memory, then warp 0 reducing those, with a careful
# extra `__syncthreads()` so that every lane has read the broadcast result
# before the scratch is reused.  That is 25 lines of `common.cuh` plus the
# shared-memory size argument at every launch site.
#
# Here it is `tl.sum(x * x, axis=0)`.  The compiler emits the same butterfly
# shuffles and the same shared staging, chosen from the block shape.  There is
# no barrier to get wrong, which matters: the "have all lanes read the result
# before reuse" barrier is exactly the sort of thing that produces a race that
# only shows up at one block size.
#
# The two-pass structure of the CUDA kernel is kept verbatim, including the
# deliberate re-read of the row in the second pass rather than caching it: the
# row is guaranteed hot in L1 because this program just wrote it, and reading
# it back keeps the kernel valid for any hidden size instead of needing a
# compile-time bound on it.
#
# References:
#   - Zhang & Sennrich, arXiv:1910.07467.
#   - Touvron et al., "LLaMA", arXiv:2302.13971 (pre-norm + RMSNorm).
#   - Kwon et al., "PagedAttention", SOSP 2023 (vLLM; the fused add+norm).
# ===========================================================================
@triton.jit
def _rmsnorm_kernel(Residual, X, W, Y, cols, eps,
                    FUSE_RESIDUAL: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = row * cols
    offs = tl.arange(0, BLOCK)

    # ---- pass 1: sum of squares (and, fused, the residual update) ----
    ss = tl.zeros((BLOCK,), dtype=tl.float32)
    for c0 in range(0, cols, BLOCK):
        cols_i = c0 + offs
        mask = cols_i < cols
        if FUSE_RESIDUAL:
            v = tl.load(Residual + base + cols_i, mask=mask, other=0.0)
            v += tl.load(X + base + cols_i, mask=mask, other=0.0)
            tl.store(Residual + base + cols_i, v, mask=mask)
        else:
            v = tl.load(X + base + cols_i, mask=mask, other=0.0)
        ss += v * v
    inv = 1.0 / tl.sqrt(tl.sum(ss, axis=0) / cols + eps)

    # ---- pass 2: rescale and apply the learned gain ----
    for c0 in range(0, cols, BLOCK):
        cols_i = c0 + offs
        mask = cols_i < cols
        if FUSE_RESIDUAL:
            v = tl.load(Residual + base + cols_i, mask=mask, other=0.0)
        else:
            v = tl.load(X + base + cols_i, mask=mask, other=0.0)
        g = tl.load(W + cols_i, mask=mask, other=0.0)
        tl.store(Y + base + cols_i, v * inv * g, mask=mask)


def _block_for(cols):
    return min(4096, max(64, triton.next_power_of_2(cols)))


def rmsnorm(x, w, y, eps):
    rows, cols = x.shape
    _rmsnorm_kernel[(rows,)](x, x, w, y, cols, eps, FUSE_RESIDUAL=False,
                             BLOCK=_block_for(cols), num_warps=8)
    return y


def add_rmsnorm(residual, x, w, y, eps):
    """residual += x ; y = rmsnorm(residual) * w -- both outputs in one pass."""
    rows, cols = residual.shape
    _rmsnorm_kernel[(rows,)](residual, x, w, y, cols, eps, FUSE_RESIDUAL=True,
                             BLOCK=_block_for(cols), num_warps=8)
    return y
