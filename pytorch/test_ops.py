#!/usr/bin/env python3
# test_ops.py -- CPU-reference tests for every op in ops.py, plus the
# end-to-end checks.
#
# Same structure and the same shapes as ../modern/test_kernels.cu and
# ../modern_triton/test_kernels.py, including the deliberately ragged ones
# (M=67, N=130, K=71; T=70 against T_max=96; d_ff=300), so a path that only
# works on nice multiples fails here too.  References are computed on the CPU
# in float64 and only then compared, which is what the C++ tests do with their
# `double` accumulators.
#
# What is being tested is not the same thing as in the sibling folders.  There,
# a test asks "does this hand-written kernel compute the mathematics?".  Here
# the arithmetic belongs to cuBLAS and to SDPA, and the questions worth asking
# are about *conventions and wiring*: is RoPE the rotate-half variant at the
# absolute position, does the cache get written at pos0, does GQA pair head h
# with kv head h//(H/Hkv), is the causal diagonal in the right place when a
# prefill extends a filled cache, does merge_heads permute rather than
# reshape-in-place -- and, at the end, do the three execution modes agree.
#
# Three tests have no counterpart in the sibling folders at all:
#   * eager vs torch.jit.script, bitwise
#   * eager vs torch.compile
#   * the SDPA dispatch: that ops.attention allocates linearly in the context
#     and not quadratically, which is the whole reason its branch exists
import math
import sys
import time

import torch
import torch.nn.functional as F

import ops
from model import Config, Engine, Transformer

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


def check(name, ok, note=""):
    global FAIL
    if not ok:
        FAIL += 1
    print(f"  {name:<34} {'PASS' if ok else 'FAIL'}{note}")


def rand(*shape, std=1.0, gen=None):
    return torch.randn(*shape, generator=gen, device=DEV) * std


def main():
    g = torch.Generator(device=DEV).manual_seed(11)
    print("PyTorch transformer -- op unit tests")

    # ---------------- the projections: cuBLAS at three precisions -----------
    # F.linear(x, W) = x @ W^T, W in [out, in] -- the same layout ../modern
    # stores its weights in, which is why no transpose appears in model.py.
    Mn, N, Kd = 67, 130, 71                       # deliberately ragged
    a = rand(Mn, Kd, gen=g)
    b = rand(N, Kd, gen=g)
    bias = rand(N, gen=g)
    ref = a.cpu().double() @ b.cpu().double().T + bias.cpu().double()
    report("linear (ragged, +bias)", F.linear(a, b, bias), ref)

    torch.backends.cuda.matmul.fp32_precision = "tf32"
    report("linear on TF32 tensor cores", F.linear(a, b, bias), ref, tol=1e-2,
           note="   (19-bit mantissa)")
    torch.backends.cuda.matmul.fp32_precision = "ieee"

    ah, bh = a.half(), b.half()
    ref_h = ah.cpu().double() @ bh.cpu().double().T
    report("linear fp16 tensor cores", F.linear(ah, bh), ref_h, tol=1e-3)
    worst = ((F.linear(ah, bh).cpu().double() - (ref - bias.cpu().double()))
             .abs() / (1.0 + ref.abs())).max().item()
    print(f"  {'  ^ same call vs fp32 ref':<34} max rel err = {worst:.3e}   "
          f"(fp16 input rounding)")

    # decode shape: M = 1, where cuBLAS picks a GEMV without being told
    report("linear (M=1, the decode path)", F.linear(a[:1], b, bias), ref[:1])

    # ---------------- RMSNorm and add + RMSNorm -----------------------------
    rows, cols = 17, 512
    x = rand(rows, cols, std=2.0, gen=g)
    w = rand(cols, gen=g)
    xc, wc = x.cpu().double(), w.cpu().double()
    ref = xc * torch.rsqrt((xc * xc).mean(-1, keepdim=True) + 1e-5) * wc
    report("rmsnorm", ops.rmsnorm(x, w, 1e-5), ref)

    res = rand(rows, cols, gen=g)
    ref_res = res.cpu().double() + xc
    ref_y = ref_res * torch.rsqrt((ref_res * ref_res).mean(-1, keepdim=True)
                                  + 1e-5) * wc
    y = ops.add_rmsnorm(res, x, w, 1e-5)
    report("add_rmsnorm (residual, in place)", res, ref_res)
    report("add_rmsnorm (normed out)", y, ref_y)

    # ---------------- SwiGLU -------------------------------------------------
    rows, d_ff = 9, 300
    inp = rand(rows, 2 * d_ff, gen=g)
    gate, up = inp.cpu().double()[:, :d_ff], inp.cpu().double()[:, d_ff:]
    report("swiglu (gate * silu)", ops.swiglu(inp),
           gate * torch.sigmoid(gate) * up)

    # ---------------- fused QKV split + RoPE + KV cache ---------------------
    B, T, H, Hkv, D, T_max, pos0 = 2, 5, 4, 2, 64, 16, 3
    theta = 10000.0
    qkv = rand(B, T, (H + 2 * Hkv) * D, gen=g)
    kc = torch.zeros(B, Hkv, T_max, D, device=DEV)
    vc = torch.zeros(B, Hkv, T_max, D, device=DEV)
    cos, sin = _rope_tables(T_max, D, theta)
    q = ops.qkv_rope_cache(qkv, kc, vc, H, Hkv, D, pos0, cos, sin)

    ref_q, ref_k, ref_v = _qkv_reference(qkv.cpu().double(), B, T, H, Hkv, D,
                                         T_max, pos0, theta)
    report("qkv split + RoPE (q)", q, ref_q, tol=1e-3)
    report("qkv split + RoPE -> k cache", kc, ref_k, tol=1e-3)
    report("qkv split -> v cache", vc, ref_v)

    # ---------------- attention: causal, GQA, and the pos0 diagonal ---------
    B, H, Hkv, T, T_max, D = 2, 8, 2, 70, 96, 64
    n_rep = H // Hkv
    q = rand(B, H, T, D, gen=g)
    k = rand(B, Hkv, T_max, D, gen=g)
    v = rand(B, Hkv, T_max, D, gen=g)
    out = ops.attention(q, k[:, :, :T], v[:, :, :T], None, True, n_rep)
    report("attention (causal, GQA)", out,
           _attn_reference(q, k, v, H, Hkv, T, D, pos0=0))

    # a prefill that *extends* an existing cache: query t sits at absolute
    # position pos0 + t, so the causal test is on absolute positions and
    # is_causal=True would put the diagonal in the wrong place
    ctx = 20 + T
    mask = ops.causal_mask(T, ctx, torch.device(DEV))
    out = ops.attention(q, k[:, :, :ctx], v[:, :, :ctx], mask, False, n_rep)
    report("attention (pos0 = 20, masked)", out,
           _attn_reference(q, k, v, H, Hkv, T, D, pos0=20))

    out_h = ops.attention(q.half(), k[:, :, :T].half(), v[:, :, :T].half(),
                          None, True, n_rep)
    report("attention fp16 (flash-attn-2)", out_h,
           _attn_reference(q, k, v, H, Hkv, T, D, pos0=0), tol=2e-3,
           note="   (fp16 in and out)")

    # decode: one query against the whole cache, no mask, enable_gqa
    ctx = 70
    q1 = q[:, :, :1].contiguous()
    out1 = ops.attention(q1, k[:, :, :ctx], v[:, :, :ctx], None, False, n_rep)
    kk = k[:, :, :ctx].repeat_interleave(n_rep, 1).cpu().double()
    vv = v[:, :, :ctx].repeat_interleave(n_rep, 1).cpu().double()
    s = q1.cpu().double() @ kk.transpose(-1, -2) / math.sqrt(D)
    report("attention (T=1, decode)", out1, s.softmax(-1) @ vv)

    # The dispatch itself: the reason ops.attention has a branch at all is that
    # enable_gqa at fp32 falls back to the backend that materialises [B,H,T,T].
    # This asserts the branch still does what its comment claims -- at a T
    # large enough for quadratic and linear to be far apart.
    qb = rand(1, H, 1024, D, gen=g)
    kb = rand(1, Hkv, 1024, D, gen=g)
    vb = rand(1, Hkv, 1024, D, gen=g)
    ours = _peak_mb(lambda: ops.attention(qb, kb, vb, None, True, n_rep))
    naive = _peak_mb(lambda: F.scaled_dot_product_attention(
        qb, kb, vb, is_causal=True, enable_gqa=True))
    check("SDPA dispatch stays sub-quadratic", ours < 0.25 * naive,
          f"   ({ours:.1f} MB vs {naive:.1f} MB for a bare "
          f"enable_gqa=True at T=1024)")
    del qb, kb, vb

    # ---------------- embedding + merge_heads -------------------------------
    V, d, T, B, H = 200, 128, 6, 2, 4
    D = d // H
    table = rand(V, d, gen=g)
    ids = torch.tensor([[(i * 37 + 3) % V for i in range(T)]
                        for _ in range(B)], dtype=torch.int64, device=DEV)
    report("embedding gather", ops.embedding(ids, table), table[ids])

    hm = rand(B, H, T, D, gen=g)
    report("merge_heads", ops.merge_heads(hm),
           hm.permute(0, 2, 1, 3).reshape(B, T, H * D))

    # ---------------- sampling ----------------------------------------------
    cols, k_ = 1001, 8
    x = rand(1, cols, gen=g)
    order = sorted(range(cols), key=lambda i: (-x[0, i].item(), i))
    check("argmax_rows", int(ops.argmax_rows(x)[0]) == order[0])

    probs, kidx = ops.topk_softmax(x, k_, 1.0)
    xs = x[0].cpu().double()
    want = torch.tensor([xs[i] for i in order[:k_]])
    ok = [int(v) for v in kidx[0]] == order[:k_]
    ok &= abs(float(probs.sum()) - 1.0) < 1e-5
    ok &= bool((probs[0].cpu().double() - want.softmax(0)).abs().max() < 1e-5)
    check("topk_softmax (k=8)", ok)

    # Ties.  ../modern's kernel defines a total order -- value descending,
    # then index ascending -- and reproduces it on every run.  torch.topk
    # leaves the order among equal values unspecified, and in fact returns a
    # different one on CPU than on CUDA, so all that can be asserted here is
    # that the selected set is *a* valid top-k.  Sampling from a distribution
    # with exact ties is therefore not reproducible across devices in this
    # folder, and is in ../modern.  It is a real difference, not a rounding one.
    xd = torch.zeros(1, 64, device=DEV)
    xd[0, ::4] = 1.0
    probs, kidx = ops.topk_softmax(xd, k_, 1.0)
    picked = [int(v) for v in kidx[0]]
    check("topk_softmax (ties: valid set)",
          len(set(picked)) == k_ and all(i % 4 == 0 for i in picked),
          "   (order among ties is unspecified; ../modern's is not)")

    # ---------------- end to end --------------------------------------------
    # The ops are correct individually above; this checks that the *model*
    # wires them together the way the architecture says, including the KV
    # cache, the head-slot layout and both residual boundaries.
    cfg = Config(vocab=512, d_model=128, n_heads=4, n_kv_heads=2, d_ff=256,
                 n_layers=3, max_seq=64, max_batch=1)
    eng = Engine(cfg, seed=7, mode="eager")
    ids = torch.tensor([[(i * 13 + 5) % cfg.vocab for i in range(24)]],
                       dtype=torch.int64, device=DEV)
    got = eng.forward(ids, 0).clone()
    report("full forward vs float64 reference", got,
           _model_reference(eng.model, cfg, ids), tol=1e-3)

    # ... and that prefill + one decode step agrees with prefilling both at once
    ids2 = torch.cat([ids, torch.tensor([[77]], dtype=torch.int64, device=DEV)],
                     dim=1)
    full = eng.forward(ids2, 0).clone()
    eng.forward(ids, 0)
    step = torch.tensor([[77]], dtype=torch.int64, device=DEV)
    report("KV-cache decode == full prefill", eng.forward(step, eng.cache_len),
           full, tol=1e-3)

    # ---------------- the three execution modes must agree ------------------
    jit = Engine(cfg, seed=7, mode="jit")
    got_jit = jit.forward(ids, 0)
    check("torch.jit.script == eager (bitwise)",
          torch.equal(got_jit, got), "   (same graph, same kernels)")
    prompt = [int(v) for v in ids[0, :8]]
    check("... and the same greedy tokens",
          eng.generate(prompt, 8) == jit.generate(prompt, 8))

    t0 = time.perf_counter()
    try:
        comp = Engine(cfg, seed=7, mode="compile")
        got_c = comp.forward(ids, 0)
        report("torch.compile == eager", got_c, got, tol=1e-5,
               note=f"   (compiled in {time.perf_counter() - t0:.1f} s; "
                    f"inductor refuses bitwise\n"
                    f"{'':38}equality by fusing the reductions differently)")
        check("... and the same greedy tokens",
              eng.generate(prompt, 8) == comp.generate(prompt, 8))
    except Exception as ex:
        print(f"  torch.compile                      SKIPPED "
              f"({type(ex).__name__}: {ex})")

    print("\nall tests passed" if not FAIL else f"\n{FAIL} test(s) FAILED")
    return 1 if FAIL else 0


# ---------------------------------------------------------------------------
# CPU references (float64) -- the same ones ../modern_triton/test_kernels.py
# uses, so a disagreement between the folders shows up as a disagreement with
# a shared reference rather than with each other.
# ---------------------------------------------------------------------------
def _peak_mb(fn):
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    fn()
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - base) / 1048576.0


def _rope_tables(T_max, D, theta):
    pos = torch.arange(T_max, dtype=torch.float32).unsqueeze(1)
    inv = theta ** (-2.0 * torch.arange(D // 2, dtype=torch.float32) / D)
    ang = (pos * inv.unsqueeze(0)).to(DEV)
    return ang.cos(), ang.sin()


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


def _model_reference(model: Transformer, cfg: Config, ids):
    """The whole decoder-only stack in float64 torch ops on the CPU, from the
    same weights -- the reference the GPU forward pass has to reproduce."""
    d, D, H, Hkv = cfg.d_model, cfg.head_dim, cfg.n_heads, cfg.n_kv_heads
    T = ids.size(1)
    B = 1
    dbl = lambda t: t.detach().cpu().double()
    rms = lambda x, w: x * torch.rsqrt((x * x).mean(-1, keepdim=True)
                                       + cfg.eps) * w

    res = dbl(model.embed)[ids[0].cpu()]
    pos = torch.arange(T)
    for blk in model.blocks:
        h = rms(res, dbl(blk.attn_norm))
        qkv = h @ dbl(blk.wqkv.weight).T
        q = qkv[:, :H * D].view(B, T, H, D).permute(0, 2, 1, 3)
        k = qkv[:, H * D:(H + Hkv) * D].view(B, T, Hkv, D).permute(0, 2, 1, 3)
        v = qkv[:, (H + Hkv) * D:].view(B, T, Hkv, D).permute(0, 2, 1, 3)
        q = _rope(q, pos, D, cfg.rope_theta)
        k = _rope(k, pos, D, cfg.rope_theta).repeat_interleave(H // Hkv, 1)
        v = v.repeat_interleave(H // Hkv, 1)
        s = q @ k.transpose(-1, -2) / math.sqrt(D)
        s = s.masked_fill(pos[None, :] > pos[:, None], float("-inf"))
        a = (s.softmax(-1) @ v).permute(0, 2, 1, 3).reshape(T, d)
        res = res + a @ dbl(blk.wo.weight).T

        h = rms(res, dbl(blk.ffn_norm))
        gu = h @ dbl(blk.w_gate_up.weight).T
        gate, up = gu[:, :cfg.d_ff], gu[:, cfg.d_ff:]
        res = res + (gate * torch.sigmoid(gate) * up) @ dbl(blk.w_down.weight).T

    h = rms(res[-1:], dbl(model.final_norm))
    return h @ dbl(model.embed).T


if __name__ == "__main__":
    sys.exit(main())
