#!/usr/bin/env python3
# test_kernels.py -- CPU-reference tests for every Triton kernel.
#
# Same structure and the same shapes as ../modern/test_kernels.cu, including
# the deliberately ragged ones (M=67, N=130, K=71; T=70 against T_max=96;
# d_ff=300), so that a kernel which only works on nice multiples fails here.
# References are computed on the CPU in float64 and only then narrowed, which
# is what the C++ tests do with their `double` accumulators.
import math
import sys

import torch

import kernels as K
import model as M

DEV = "cuda"
FAIL = 0


def report(name, got, ref, tol=2e-4, note=""):
    global FAIL
    got = got.detach().float().cpu().reshape(-1).double()
    ref = ref.detach().float().cpu().reshape(-1).double()
    worst = ((got - ref).abs() / (1.0 + ref.abs())).max().item()
    ok = worst <= tol
    if not ok:
        FAIL += 1
    print(f"  {name:<34} max rel err = {worst:.3e}   "
          f"{'PASS' if ok else 'FAIL'}{note}")
    return worst


def check(name, ok):
    global FAIL
    if not ok:
        FAIL += 1
    print(f"  {name:<34} {'PASS' if ok else 'FAIL'}")


def rand(*shape, std=1.0, gen=None):
    return torch.randn(*shape, generator=gen, device=DEV) * std


def main():
    g = torch.Generator(device=DEV).manual_seed(11)
    print("Triton transformer -- kernel unit tests")

    # ---------------- blocked matmul: ragged shape, B^T + bias + alpha ------
    Mn, N, Kd = 67, 130, 71
    a = rand(Mn, Kd, gen=g)
    b = rand(N, Kd, gen=g)
    bias = rand(N, gen=g)
    ref = (a.cpu().double() @ b.cpu().double().T * 0.5 + bias.cpu().double())
    c = torch.empty(Mn, N, device=DEV)
    K.sgemm(a, b, c, bias, trans_b=True, alpha=0.5)
    report("matmul blocked (ragged)", c, ref)

    # B as [K, N] -- the trans_b=False stride path
    bt = b.T.contiguous()
    K.sgemm(a, bt, c, bias, trans_b=False, alpha=0.5)
    report("matmul blocked (B = [K, N])", c, ref)

    # ---------------- aligned shape, GEMV, TF32 and the tensor cores --------
    Mn, N, Kd = 256, 256, 128
    a = rand(Mn, Kd, gen=g)
    b = rand(N, Kd, gen=g)
    ref = a.cpu().double() @ b.cpu().double().T
    c = torch.empty(Mn, N, device=DEV)
    K.sgemm(a, b, c, trans_b=True)
    report("matmul (aligned fast path)", c, ref)

    c4 = torch.empty(4, N, device=DEV)
    K.gemv(a[:4].contiguous(), b, c4)
    report("gemv (decode path)", c4, ref[:4])

    K.sgemm(a, b, c, trans_b=True, prec="tf32")
    report("matmul on TF32 tensor cores", c, ref, tol=1e-2,
           note="   (19-bit mantissa)")

    ah = torch.empty(Mn, Kd, device=DEV, dtype=torch.float16)
    bh = torch.empty(N, Kd, device=DEV, dtype=torch.float16)
    K.cast_to_half(a.reshape(-1), ah.reshape(-1))
    K.cast_to_half(b.reshape(-1), bh.reshape(-1))
    check("cast_to_half", torch.equal(ah, a.half()) and torch.equal(bh, b.half()))
    # The reference for the tensor-core path must use fp16-rounded *inputs*:
    # the kernel accumulates in fp32, so the only error it may show is the
    # fp16 representation error of A and B, not drift with K.
    ref_h = ah.cpu().double() @ bh.cpu().double().T
    K.sgemm(ah, bh, c, trans_b=True)
    report("hgemm fp16 tensor cores", c, ref_h, tol=1e-5)
    worst = ((c.cpu().double() - ref).abs() / (1.0 + ref.abs())).max().item()
    print(f"  {'  ^ same kernel vs fp32 ref':<34} max rel err = {worst:.3e}   "
          f"(fp16 input rounding)")

    # ---------------- RMSNorm and the fused add + RMSNorm -------------------
    rows, cols = 17, 512
    x = rand(rows, cols, std=2.0, gen=g)
    w = rand(cols, gen=g)
    xc, wc = x.cpu().double(), w.cpu().double()
    ref = xc * torch.rsqrt((xc * xc).mean(-1, keepdim=True) + 1e-5) * wc
    y = torch.empty_like(x)
    K.rmsnorm(x, w, y, 1e-5)
    report("rmsnorm", y, ref)

    res = rand(rows, cols, gen=g)
    ref_res = res.cpu().double() + xc
    ref_y = ref_res * torch.rsqrt((ref_res * ref_res).mean(-1, keepdim=True)
                                  + 1e-5) * wc
    K.add_rmsnorm(res, x, w, y, 1e-5)
    report("add_rmsnorm (residual out)", res, ref_res)
    report("add_rmsnorm (normed out)", y, ref_y)

    # ---------------- SwiGLU -----------------------------------------------
    rows, d_ff = 9, 300
    inp = rand(rows, 2 * d_ff, gen=g)
    gate, up = inp.cpu().double()[:, :d_ff], inp.cpu().double()[:, d_ff:]
    ref = gate * torch.sigmoid(gate) * up
    out = torch.empty(rows, d_ff, device=DEV)
    K.swiglu(inp, out, rows, d_ff)
    report("swiglu (fused gate*up)", out, ref)

    # ---------------- fused QKV split + RoPE + KV cache ---------------------
    B, T, H, Hkv, D, T_max, pos0 = 2, 5, 4, 2, 64, 16, 3
    theta = 10000.0
    qkv = rand(B, T, (H + 2 * Hkv) * D, gen=g)
    q = torch.zeros(B, H, T, D, device=DEV)
    kc = torch.zeros(B, Hkv, T_max, D, device=DEV)
    vc = torch.zeros(B, Hkv, T_max, D, device=DEV)
    K.qkv_rope_cache(qkv, q, kc, vc, B, T, H, Hkv, D, T_max, pos0, theta)

    ref_q, ref_k, ref_v = _qkv_reference(qkv.cpu().double(), B, T, H, Hkv, D,
                                         T_max, pos0, theta)
    report("qkv split + RoPE (q)", q, ref_q, tol=1e-3)
    report("qkv split + RoPE -> k cache", kc, ref_k, tol=1e-3)
    report("qkv split -> v cache", vc, ref_v)

    # ---------------- FlashAttention prefill (causal, GQA) ------------------
    B, H, Hkv, T, T_max, D = 2, 8, 2, 70, 96, 64
    q = rand(B, H, T, D, gen=g)
    k = rand(B, Hkv, T_max, D, gen=g)
    v = rand(B, Hkv, T_max, D, gen=g)
    out = torch.empty(B, H, T, D, device=DEV)
    K.flash_prefill(q, k, v, out, B, H, Hkv, T, T_max, D, 0)
    report("flash prefill (causal, GQA)", out,
           _attn_reference(q, k, v, H, Hkv, T, D, pos0=0))

    # a prefill that *extends* an existing cache: query t sits at absolute
    # position pos0 + t, so the causal test is on absolute positions
    K.flash_prefill(q, k, v, out, B, H, Hkv, T, T_max, D, 20)
    report("flash prefill (pos0 = 20)", out,
           _attn_reference(q, k, v, H, Hkv, T, D, pos0=20))

    K.flash_prefill(q, k, v, out, B, H, Hkv, T, T_max, D, 0, prec="tf32")
    report("flash prefill on TF32", out,
           _attn_reference(q, k, v, H, Hkv, T, D, pos0=0), tol=1e-2,
           note="   (tl.dot's default)")

    # ---------------- Flash-Decoding: one query, split-K merge --------------
    ctx = 70
    q1 = q[:, :, 0].contiguous()
    out1 = torch.empty(B, H, D, device=DEV)
    K.flash_decode(q1, k, v, out1, B, H, Hkv, ctx, T_max, D)
    kk = k[:, :, :ctx].repeat_interleave(H // Hkv, 1).cpu().double()
    vv = v[:, :, :ctx].repeat_interleave(H // Hkv, 1).cpu().double()
    s = (q1.cpu().double().unsqueeze(2) @ kk.transpose(-1, -2)).squeeze(2) \
        / math.sqrt(D)
    report("flash decode (split-K merge)", out1,
           (s.softmax(-1).unsqueeze(2) @ vv).squeeze(2))

    # ---------------- embedding + merge_heads -------------------------------
    V, d, T, B, H = 200, 128, 6, 2, 4
    D = d // H
    table = rand(V, d, gen=g)
    ids = torch.tensor([(i * 37 + 3) % V for i in range(B * T)],
                       dtype=torch.int32, device=DEV)
    y = torch.empty(B * T, d, device=DEV)
    K.embedding(ids, table, y, B * T, d)
    report("embedding gather", y, table[ids.long()])

    hm = rand(B, H, T, D, gen=g)
    mg = torch.empty(B, T, H * D, device=DEV)
    K.merge_heads(hm, mg, B, T, H, D)
    report("merge_heads", mg, hm.permute(0, 2, 1, 3).reshape(B, T, H * D))

    # ---------------- sampling ----------------------------------------------
    cols, k_ = 1001, 8
    x = rand(1, cols, gen=g)
    idx = torch.empty(1, dtype=torch.int32, device=DEV)
    K.argmax_rows(x, idx, 1, cols)
    order = sorted(range(cols), key=lambda i: (-x[0, i].item(), i))
    check("argmax_rows", int(idx[0]) == order[0])

    probs = torch.empty(1, k_, device=DEV)
    kidx = torch.empty(1, k_, dtype=torch.int32, device=DEV)
    K.topk_softmax(x, probs, kidx, 1, cols, k_, 1.0)
    xs = x[0].cpu().double()
    want = torch.tensor([xs[i] for i in order[:k_]])
    ok = [int(v) for v in kidx[0]] == order[:k_]
    ok &= abs(float(probs.sum()) - 1.0) < 1e-5
    ok &= bool((probs[0].cpu().double() - want.softmax(0)).abs().max() < 1e-5)
    check("topk_softmax (k=8)", ok)

    # duplicated logits must not break the (value desc, index asc) order
    xd = torch.zeros(1, 64, device=DEV)
    xd[0, ::4] = 1.0
    K.topk_softmax(xd, probs, kidx, 1, 64, k_, 1.0)
    check("topk_softmax (ties)", [int(v) for v in kidx[0]] == list(range(0, 32, 4)))

    # ---------------- end to end: the whole stack vs a torch reference ------
    # The kernels are correct individually above; this checks that the *model*
    # wires them together the way the architecture says, including the two
    # fused add+norm boundaries, the head-slot layout and the KV cache.
    cfg = M.Config(vocab=512, d_model=128, n_heads=4, n_kv_heads=2, d_ff=256,
                   n_layers=3, max_seq=64, max_batch=1)
    mdl = M.Model(cfg, seed=7)
    ids = torch.tensor([(i * 13 + 5) % cfg.vocab for i in range(24)],
                       dtype=torch.int32, device=DEV)
    got = mdl.forward(ids, 1, 24, 0).clone()
    report("full forward vs torch reference", got, _model_reference(mdl, ids),
           tol=1e-3)

    # ... and that prefill + one decode step agrees with prefilling both at once
    ids2 = torch.cat([ids, torch.tensor([77], dtype=torch.int32, device=DEV)])
    full = mdl.forward(ids2, 1, 25, 0).clone()
    mdl.forward(ids, 1, 24, 0)
    mdl.ws.ids[0] = 77
    stepped = mdl.forward(mdl.ws.ids[:1], 1, 1, mdl.cache_len).clone()
    report("KV-cache decode == full prefill", stepped, full, tol=1e-3)

    print("\nall tests passed" if not FAIL else f"\n{FAIL} test(s) FAILED")
    return 1 if FAIL else 0


# ---------------------------------------------------------------------------
# CPU references
# ---------------------------------------------------------------------------
def _rope(x, pos, D, theta):
    """rotate-half RoPE on [..., T, D], positions `pos` of length T."""
    p = torch.arange(D // 2, dtype=torch.float64)
    inv = theta ** (-2.0 * p / D)
    ang = pos.double()[:, None] * inv[None, :]
    cs, sn = ang.cos(), ang.sin()
    x0, x1 = x[..., :D // 2], x[..., D // 2:]
    return torch.cat([x0 * cs - x1 * sn, x1 * cs + x0 * sn], -1)


def _qkv_reference(qkv, B, T, H, Hkv, D, T_max, pos0, theta):
    pos = torch.arange(pos0, pos0 + T)
    q = qkv[:, :, :H * D].view(B, T, H, D).permute(0, 2, 1, 3)
    k = qkv[:, :, H * D:(H + Hkv) * D].view(B, T, Hkv, D).permute(0, 2, 1, 3)
    v = qkv[:, :, (H + Hkv) * D:].view(B, T, Hkv, D).permute(0, 2, 1, 3)
    ref_k = torch.zeros(B, Hkv, T_max, D, dtype=torch.float64)
    ref_v = torch.zeros(B, Hkv, T_max, D, dtype=torch.float64)
    ref_k[:, :, pos0:pos0 + T] = _rope(k, pos, D, theta)
    ref_v[:, :, pos0:pos0 + T] = v
    return _rope(q, pos, D, theta), ref_k, ref_v


def _attn_reference(q, k, v, H, Hkv, T, D, pos0):
    ctx = pos0 + T
    kk = k[:, :, :ctx].repeat_interleave(H // Hkv, 1).cpu().double()
    vv = v[:, :, :ctx].repeat_interleave(H // Hkv, 1).cpu().double()
    s = q.cpu().double() @ kk.transpose(-1, -2) / math.sqrt(D)
    qp = torch.arange(pos0, pos0 + T)[:, None]
    kp = torch.arange(ctx)[None, :]
    return s.masked_fill(kp > qp, float("-inf")).softmax(-1) @ vv


def _model_reference(mdl, ids):
    """The whole decoder-only stack in torch ops, float64, from the same
    weights -- the reference the Triton forward pass has to reproduce."""
    c = mdl.cfg
    d, D, H, Hkv = c.d_model, c.head_dim, c.n_heads, c.n_kv_heads
    T = ids.numel()
    B = 1
    dbl = lambda t: t.detach().cpu().double()
    rms = lambda x, w: x * torch.rsqrt((x * x).mean(-1, keepdim=True)
                                       + c.eps) * w

    res = dbl(mdl.embed)[ids.long().cpu()]
    h = rms(res, dbl(mdl.layers[0].attn_norm))
    pos = torch.arange(T)
    for i, L in enumerate(mdl.layers):
        qkv = h @ dbl(L.wqkv).T
        q = qkv[:, :H * D].view(B, T, H, D).permute(0, 2, 1, 3)
        k = qkv[:, H * D:(H + Hkv) * D].view(B, T, Hkv, D).permute(0, 2, 1, 3)
        v = qkv[:, (H + Hkv) * D:].view(B, T, Hkv, D).permute(0, 2, 1, 3)
        q = _rope(q, pos, D, c.rope_theta)
        k = _rope(k, pos, D, c.rope_theta).repeat_interleave(H // Hkv, 1)
        v = v.repeat_interleave(H // Hkv, 1)
        s = q @ k.transpose(-1, -2) / math.sqrt(D)
        s = s.masked_fill(pos[None, :] > pos[:, None], float("-inf"))
        a = (s.softmax(-1) @ v).permute(0, 2, 1, 3).reshape(T, d)
        res = res + a @ dbl(L.wo).T
        h = rms(res, dbl(L.ffn_norm))

        gu = h @ dbl(L.w_gate_up).T
        gate, up = gu[:, :c.d_ff], gu[:, c.d_ff:]
        res = res + (gate * torch.sigmoid(gate) * up) @ dbl(L.w_down).T
        nxt = (mdl.layers[i + 1].attn_norm if i + 1 < c.n_layers
               else mdl.final_norm)
        h = rms(res, dbl(nxt))
    return (h[-1:] @ dbl(mdl.embed).T)


if __name__ == "__main__":
    sys.exit(main())
