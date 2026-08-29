# sampling.py -- greedy and top-k sampling over the vocabulary logits.
import triton
import triton.language as tl

NEG = tl.constexpr(float("-inf"))


# ===========================================================================
# _argmax_rows_kernel -- greedy decoding
# ---------------------------------------------------------------------------
# One program per logit row, walking the vocabulary in blocks and carrying the
# best (value, index) pair.  Ties go to the lowest index.  Doing this on-device
# avoids copying a whole [rows, vocab] logit tensor to the host once per
# generated token -- at vocab = 8192 that is 32 KB per token per sequence, on
# the critical path of every decode step.
#
# --- what Triton changes -------------------------------------------------
# ../modern/sampling.cu reduces *pairs*: the butterfly shuffle exchanges both
# the value and the index and re-implements the comparison at every step, which
# is why that kernel cannot use the `block_reduce` helper in common.cuh and
# open-codes its own.  Triton has no pair reduction, so the pair is recovered
# in two steps instead: reduce the values with `tl.max`, then take
# `tl.min` over the indices that attain it.  Two reductions rather than one,
# but each is a single intrinsic and the tie-breaking rule is stated once
# instead of being spread over three comparison expressions.
#
# Reference: Harris, "Optimizing Parallel Reduction in CUDA" (2007).
# ===========================================================================
@triton.jit
def _argmax_rows_kernel(Logits, Out, cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = row.to(tl.int64) * cols
    offs = tl.arange(0, BLOCK)

    best_v = float("-inf")
    best_i = cols
    for c0 in range(0, cols, BLOCK):
        idx = c0 + offs
        mask = idx < cols
        v = tl.load(Logits + base + idx, mask=mask, other=NEG)
        m = tl.max(v, axis=0)
        i = tl.min(tl.where(v == m, idx, cols), axis=0)
        upd = (m > best_v) | ((m == best_v) & (i < best_i))
        best_v = tl.where(upd, m, best_v)
        best_i = tl.where(upd, i, best_i)
    tl.store(Out + row, best_i)


def argmax_rows(logits, out, rows, cols):
    BLOCK = min(4096, max(64, triton.next_power_of_2(cols)))
    _argmax_rows_kernel[(rows,)](logits, out, cols, BLOCK=BLOCK, num_warps=8)
    return out


# ===========================================================================
# _topk_softmax_kernel -- top-k sampling with temperature, GPU side
# ---------------------------------------------------------------------------
# Greedy decoding is degenerate for real generation; production decoders
# truncate the distribution (top-k / top-p) and sample from what is left.  This
# kernel does the GPU half: extract the k largest logits of each row and return
# their re-normalised, temperature-scaled probabilities, so the host only ever
# sees 2k numbers per token instead of a whole vocabulary row.
#
# Algorithm: **k rounds of thresholded arg-max, no sort.**
#   Round r finds the largest (value, index) pair strictly "below" the winner
#   of round r-1 in the total order (value descending, index ascending).
#   Carrying the previous winner as a threshold turns each round into an
#   ordinary reduction with one extra predicate: nothing is marked, compacted
#   or sorted, and duplicated logit values are handled correctly because the
#   index is part of the order.
#   Cost: k reductions over the row.  For k <= 64 against a vocabulary in the
#   tens of thousands this is far cheaper than any sort, which is why real
#   engines use selection here.
#
# The k survivors are then softmaxed *among themselves* with temperature,
#     p_i = exp((z_i - z_max)/T) / sum_j exp((z_j - z_max)/T),
# the standard top-k renormalisation; the host draws from that categorical
# distribution with its own RNG.
#
# --- what Triton changes -------------------------------------------------
# The CUDA kernel has to park each round's winner in shared memory (`kval[r]`,
# written by thread 0) and re-read it, with three `__syncthreads()` per round
# to order the write against the next round's read.  A Triton program is a
# single value-level thread of control, so the winners accumulate in a
# [BLOCK_K] register vector via `tl.where(arange == r, ...)` and there are no
# barriers at all -- 3k barriers removed, and with them the class of bug where
# one of them is missing.
#
# References:
#   - Fan, Lewis & Dauphin, "Hierarchical Neural Story Generation", ACL 2018.
#   - Holtzman et al., "The Curious Case of Neural Text Degeneration",
#     ICLR 2020 (why truncation is needed at all).
# ===========================================================================
@triton.jit
def _topk_softmax_kernel(Logits, Probs, Idx, cols, k, temperature,
                         BLOCK: tl.constexpr, BLOCK_K: tl.constexpr):
    row = tl.program_id(0)
    base = row.to(tl.int64) * cols
    offs = tl.arange(0, BLOCK)
    ks = tl.arange(0, BLOCK_K)

    kvals = tl.full((BLOCK_K,), NEG, dtype=tl.float32)
    kidx = tl.zeros((BLOCK_K,), dtype=tl.int32)

    prev_v = float("inf")
    prev_i = -1
    for r in range(0, k):
        best_v = float("-inf")
        best_i = cols
        for c0 in range(0, cols, BLOCK):
            idx = c0 + offs
            mask = idx < cols
            v = tl.load(Logits + base + idx, mask=mask, other=NEG)
            # strictly below the previous winner in (value desc, index asc)
            below = (v < prev_v) | ((v == prev_v) & (idx > prev_i))
            v = tl.where(mask & below, v, NEG)
            m = tl.max(v, axis=0)
            i = tl.min(tl.where(v == m, idx, cols), axis=0)
            upd = (m > best_v) | ((m == best_v) & (i < best_i))
            best_v = tl.where(upd, m, best_v)
            best_i = tl.where(upd, i, best_i)
        kvals = tl.where(ks == r, best_v, kvals)
        kidx = tl.where(ks == r, best_i, kidx)
        prev_v = best_v
        prev_i = best_i

    # ---- softmax over the k survivors, with temperature ----
    valid = ks < k
    mx = tl.max(tl.where(valid, kvals, NEG), axis=0)
    p = tl.where(valid, tl.exp((kvals - mx) / tl.maximum(temperature, 1e-6)), 0.0)
    p = p / tl.sum(p, axis=0)
    tl.store(Probs + row * k + ks, p, mask=valid)
    tl.store(Idx + row * k + ks, kidx, mask=valid)


def topk_softmax(logits, probs, idx, rows, cols, k, temperature):
    BLOCK = min(4096, max(64, triton.next_power_of_2(cols)))
    _topk_softmax_kernel[(rows,)](logits, probs, idx, cols, k,
                                  float(temperature), BLOCK=BLOCK,
                                  BLOCK_K=max(16, triton.next_power_of_2(k)),
                                  num_warps=8)
    return probs, idx
