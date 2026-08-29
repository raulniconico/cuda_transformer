# swiglu.py -- the fused SwiGLU feed-forward activation.
import triton
import triton.language as tl


# ===========================================================================
# _swiglu_kernel
# ---------------------------------------------------------------------------
# Math (Shazeer, "GLU Variants Improve Transformer", arXiv:2002.05202):
#
#     FFN_SwiGLU(x) = ( SiLU(x W_gate) * (x W_up) ) W_down
#     SiLU(z)       = z * sigmoid(z) = z / (1 + e^-z)
#
# The 2017 FFN is a single nonlinearity, ReLU(xW1)W2.  A *gated* linear unit
# computes two projections and lets one gate the other elementwise.  Shazeer's
# ablation found SwiGLU the best GLU variant at equal parameter count; the
# LLaMA family uses it with d_ff shrunk to (2/3) of the ungated width so the
# parameter count matches.
#
# This kernel is only the elementwise part: gate and up are produced by a
# single *fused* GEMM into one [rows, 2*d_ff] buffer holding [gate | up] side
# by side.  That fusion is the optimisation that counts -- one launch instead
# of two, and the activation read from HBM once instead of twice -- because the
# elementwise step itself is ~1 flop per byte and bandwidth-bound by
# construction, so nothing inside the loop can matter.
#
# --- what Triton changes -------------------------------------------------
# ../modern/swiglu.cu carries a runtime check on three pointers before it may
# take the `float4` path:
#
#     vec = (c + 3 < d_ff) && ((uintptr_t)(g+c) & 15) == 0 && ... ;
#
# with a scalar tail for everything that fails it.  That branch exists because
# a 128-bit load traps on a misaligned address, and a row pointer into a matrix
# whose d_ff is not a multiple of 4 is misaligned.  In Triton the vector width
# of a masked `tl.load` is chosen by the compiler from the alignment and
# contiguity it can prove, so the fast path and the ragged path are the same
# three lines of source.  d_ff = 1376 here, which the CUDA kernel's guard
# happens to accept -- but only because the config was rounded to a multiple
# of 32 to make it do so.
#
# References:
#   - Shazeer, arXiv:2002.05202.
#   - Elfwing et al., "Sigmoid-Weighted Linear Units", Neural Networks 2018.
#   - Touvron et al., "LLaMA", arXiv:2302.13971 (SwiGLU at 2/3 * 4d width).
# ===========================================================================
@triton.jit
def _swiglu_kernel(In, Out, d_ff, BLOCK: tl.constexpr):
    row = tl.program_id(1)
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < d_ff
    g = tl.load(In + row * 2 * d_ff + offs, mask=mask, other=0.0)
    u = tl.load(In + row * 2 * d_ff + d_ff + offs, mask=mask, other=0.0)
    silu = g * tl.sigmoid(g)
    tl.store(Out + row * d_ff + offs, silu * u, mask=mask)


def swiglu(inp, out, rows, d_ff):
    BLOCK = 512
    _swiglu_kernel[(triton.cdiv(d_ff, BLOCK), rows)](inp, out, d_ff,
                                                     BLOCK=BLOCK, num_warps=4)
    return out
