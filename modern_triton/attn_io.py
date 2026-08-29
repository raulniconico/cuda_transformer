# attn_io.py -- fused QKV split + rotary embedding + KV-cache write.
import triton
import triton.language as tl


# ===========================================================================
# _qkv_rope_cache_kernel
# ---------------------------------------------------------------------------
# One kernel that does everything between the QKV projection and attention:
#
#   1. **Split the fused QKV buffer.**  The three projections are computed as a
#      single GEMM into [B, T, (H + 2*Hkv) * D] -- one weight matrix, one
#      launch, and the activation read from HBM once instead of three times.
#      This kernel slices that buffer into Q, K and V.
#
#   2. **Apply RoPE to Q and K** (not V).
#
#   3. **Write K and V straight into the KV cache** at their absolute
#      positions, so no separate "append to cache" pass ever touches them.
#
# Fusing the three saves two full round trips of the QKV tensor through HBM.
#
# --- Rotary Position Embedding (Su et al., "RoFormer", arXiv:2104.09864) ----
# Absolute sinusoidal PE (../vanilla/embedding.cu) *adds* position to the
# embedding.  RoPE instead *rotates* each 2-D feature pair of q and k by an
# angle proportional to the token's absolute position:
#
#     theta_p = pos * base^(-2p/D)
#     [x_p, x_{p+D/2}] <- [ x_p cos - x_{p+D/2} sin ,
#                           x_{p+D/2} cos + x_p sin ]
#
# The point is what happens inside the dot product: rotating q by m and k by n
# makes <R_m q, R_n k> depend on m and n only through (m - n).  Position enters
# attention as a pure *relative* offset, with no learned position table and no
# additive term, and the same weights extrapolate to longer contexts (and can
# be stretched -- NTK/YaRN -- by changing `base` alone).
#
# Pairing convention: the "rotate-half" pairing (p with p + D/2) used by LLaMA
# and the HuggingFace implementations, not the adjacent-pair (2i, 2i+1)
# pairing of the original paper.  The two differ by a fixed permutation of the
# head dimension and are equivalent as long as q and k use the same one.
#
# Grouped-query attention (Ainslie et al., arXiv:2305.13245) shows up here as
# nothing more than the head-slot layout: H query heads but only Hkv key/value
# heads, so the cache is Hkv/H the size.  The query-head -> KV-head mapping
# lives in the attention kernel.
#
# --- what Triton changes -------------------------------------------------
# The CUDA kernel is one thread per rotation pair, with the slot -> destination
# choice made per thread.  Here one program owns a whole (token, head-slot) and
# the D/2 pairs are a vector, so the three destinations become three branches
# on scalars that the compiler resolves once per program rather than per
# thread.  cos/sin come from `tl.cos`/`tl.sin`, which lower to the same
# `__sincosf` hardware instructions the CUDA kernel calls explicitly, and the
# inverse frequency is written as exp(-2p/D * log(theta)) because Triton
# exposes no `powf` -- an identity, not an approximation.
#
# References:
#   - Su et al., arXiv:2104.09864 (RoPE).
#   - Ainslie et al., arXiv:2305.13245 (GQA).
#   - Shazeer, arXiv:1911.02150 (MQA, the Hkv = 1 limit).
# ===========================================================================
@triton.jit
def _qkv_rope_cache_kernel(QKV, Q_out, K_cache, V_cache,
                           T, H, Hkv, D, T_max, pos0, theta,
                           BLOCK_P: tl.constexpr):
    slot = tl.program_id(1)                  # 0 .. H + 2*Hkv - 1
    bt = tl.program_id(0)                    # flat (batch, time)
    t = bt % T
    b = bt // T
    pos = pos0 + t

    p = tl.arange(0, BLOCK_P)                # rotation-pair index, < D/2
    half = D // 2
    mask = p < half

    stride = (H + 2 * Hkv) * D
    src = QKV + bt.to(tl.int64) * stride + slot * D
    x0 = tl.load(src + p, mask=mask, other=0.0)
    x1 = tl.load(src + p + half, mask=mask, other=0.0)

    if slot >= H + Hkv:                      # ---- V: copy to cache, no RoPE
        hkv = slot - H - Hkv
        dst = V_cache + (((b * Hkv + hkv) * T_max + pos)).to(tl.int64) * D
        tl.store(dst + p, x0, mask=mask)
        tl.store(dst + p + half, x1, mask=mask)
    else:
        # ---- Q or K: rotate the pair (p, p + D/2) by pos * theta^(-2p/D)
        inv_freq = tl.exp(-(2.0 * p.to(tl.float32) / D) * tl.log(theta))
        ang = pos.to(tl.float32) * inv_freq
        cs = tl.cos(ang)
        sn = tl.sin(ang)
        y0 = x0 * cs - x1 * sn
        y1 = x1 * cs + x0 * sn
        if slot < H:                         # query head -> [B, H, T, D]
            dst = Q_out + (((b * H + slot) * T + t)).to(tl.int64) * D
            tl.store(dst + p, y0, mask=mask)
            tl.store(dst + p + half, y1, mask=mask)
        else:                                # key head -> cache at `pos`
            hkv = slot - H
            dst = K_cache + (((b * Hkv + hkv) * T_max + pos)).to(tl.int64) * D
            tl.store(dst + p, y0, mask=mask)
            tl.store(dst + p + half, y1, mask=mask)


def qkv_rope_cache(qkv, q_out, k_cache, v_cache, B, T, H, Hkv, D, T_max, pos0,
                   theta):
    BLOCK_P = max(16, triton.next_power_of_2(D // 2))
    _qkv_rope_cache_kernel[(B * T, H + 2 * Hkv)](
        qkv, q_out, k_cache, v_cache, T, H, Hkv, D, T_max, pos0, float(theta),
        BLOCK_P=BLOCK_P, num_warps=2)
