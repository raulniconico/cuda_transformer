#!/usr/bin/env python3
# main.py -- demo driver and benchmarks for the PyTorch engine.
#
# The benchmark set mirrors ../modern/main.cu and ../modern_triton/main.py
# exactly -- same shapes, same iteration counts, same printed columns -- so the
# engines can be read side by side.  Two tables have no counterpart there,
# because they measure things that only exist here:
#
#   * the SDPA backend table: what `scaled_dot_product_attention` actually
#     dispatched to, and what it cost in memory.  The kernel is not a decision
#     you make in this folder, it is a decision made for you at run time, and
#     it is worth seeing it made.
#   * the eager / torch.jit.script / torch.compile table: the same model, the
#     same weights, three ways of getting the ops onto the GPU.
import argparse
import time
import warnings

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

import ops
from model import Config, Engine


class Timer:
    """cudaEvent-based timing, as in main.cu -- host clocks measure launch
    latency, not kernels."""

    def __init__(self):
        self.a = torch.cuda.Event(enable_timing=True)
        self.b = torch.cuda.Event(enable_timing=True)

    def start(self):
        self.a.record()

    def stop(self):
        self.b.record()
        torch.cuda.synchronize()
        return self.a.elapsed_time(self.b)


def _time(fn, iters):
    fn()                                   # warm up: compile, autotune, cache
    torch.cuda.synchronize()
    t = Timer()
    t.start()
    for _ in range(iters):
        fn()
    return t.stop() / iters


def _ramp(fn, seconds=0.3):
    """Run `fn` for a fraction of a second before the first measurement.

    A laptop GPU idles at a low clock and takes ~100 ms of sustained load to
    boost.  Without this, the first benchmark in the process reads ~30% slow
    and every later one reads correctly, which is a measurement artefact and
    not a property of anything in this folder."""
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        for _ in range(10):
            fn()
        torch.cuda.synchronize()


def _peak_mb(fn):
    """Peak *additional* allocation made by one call -- the number that says
    whether a fused attention kernel ran or a score matrix was built."""
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    fn()
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - base) / 1048576.0


def _tf32(on: bool):
    torch.backends.cuda.matmul.fp32_precision = "tf32" if on else "ieee"


# ---------------------------------------------------------------------------
def bench_gemm():
    print("\n== GEMM: cuBLAS through torch.matmul ==")
    print("   (../modern's hand-written register-blocked kernel reaches ~9.0 "
          "TFLOP/s here,\n    ../modern_triton's autotuned tl.dot ~6.3, "
          "../vanilla's shared-memory tile ~0.93)")
    for n in (512, 1024, 2048, 4096):
        a = torch.randn(n, n, device="cuda")
        b = torch.randn(n, n, device="cuda")
        ah, bh = a.half(), b.half()
        flop = 2.0 * n * n * n
        iters = {512: 300, 1024: 100, 2048: 20, 4096: 10}[n]

        _tf32(False)
        ms32 = _time(lambda: a @ b.T, iters)
        _tf32(True)
        mstf = _time(lambda: a @ b.T, iters)
        _tf32(False)
        ms16 = _time(lambda: ah @ bh.T, iters)
        print(f"  {n:5d}^3 : fp32 {ms32:8.3f} ms ({flop / (ms32 * 1e9):6.1f} "
              f"TFLOP/s) | tf32 {mstf:7.3f} ms ({flop / (mstf * 1e9):5.1f}) | "
              f"fp16 {ms16:7.3f} ms ({flop / (ms16 * 1e9):5.1f}) | "
              f"{ms32 / ms16:.2f}x")
        del a, b, ah, bh
        torch.cuda.empty_cache()


def _backend_of(q, k, v, gqa):
    """Which fused backend can serve this call?  SDPA does not report its
    choice, so ask it: force one backend at a time, in the priority order the
    dispatcher itself uses, and name the first that does not raise."""
    for be in (SDPBackend.FLASH_ATTENTION, SDPBackend.CUDNN_ATTENTION,
               SDPBackend.EFFICIENT_ATTENTION):
        try:
            with sdpa_kernel(be), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                               enable_gqa=gqa)
            return {SDPBackend.FLASH_ATTENTION: "flash-attn-2",
                    SDPBackend.CUDNN_ATTENTION: "cuDNN",
                    SDPBackend.EFFICIENT_ATTENTION: "mem-efficient"}[be]
        except RuntimeError:
            continue
    return "math (materialises S)"


def bench_attention():
    print("\n== attention: what SDPA dispatches to (B=1, H=8, Hkv=2, D=64, "
          "causal) ==")
    print("   same shapes as ../modern's and ../modern_triton's attention "
          "benchmarks.\n   'scratch' is the peak extra allocation of the call: "
          "0-1 MB means a fused\n   kernel ran, T^2 MB means the score matrix "
          "was built.")
    B, H, Hkv, D = 1, 8, 2, 64
    print(f"  {'':10} {'fp32 enable_gqa':>26} {'fp32 expand + SDPA':>26} "
          f"{'fp16 enable_gqa':>26}")
    for T in (128, 256, 512, 1024, 2048):
        q = torch.randn(B, H, T, D, device="cuda")
        k = torch.randn(B, Hkv, T, D, device="cuda")
        v = torch.randn(B, Hkv, T, D, device="cuda")
        ke = k.repeat_interleave(H // Hkv, 1)
        ve = v.repeat_interleave(H // Hkv, 1)
        qh, kh, vh = q.half(), k.half(), v.half()

        # The middle column pays for the expansion inside the measurement,
        # because the model does: ops.attention copies K and V every call.
        # That copy is B*H*ctx*D*4 bytes -- linear in the context, where the
        # score matrix the first column builds is quadratic in it.
        cells = []
        for qq, kk, vv, gqa in ((q, k, v, True), (q, k, v, False),
                                (qh, kh, vh, True)):
            f = (lambda qq=qq, kk=kk, vv=vv, gqa=gqa:
                 F.scaled_dot_product_attention(qq, kk, vv, is_causal=True,
                                                enable_gqa=gqa)
                 if gqa else
                 F.scaled_dot_product_attention(
                     qq, kk.repeat_interleave(H // Hkv, 1),
                     vv.repeat_interleave(H // Hkv, 1), is_causal=True))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ms, mb = _time(f, 20), _peak_mb(f)
            cells.append(f"{ms:7.3f} ms {mb:7.2f} MB")
        print(f"  T={T:<8d} " + " ".join(f"{c:>26}" for c in cells))
        if T == 128:
            names = [_backend_of(q, k, v, True), _backend_of(q, ke, ve, False),
                     _backend_of(qh, kh, vh, True)]
            print(f"  {'backend:':10} " + " ".join(f"{n:>26}" for n in names))
        del q, k, v, ke, ve, qh, kh, vh
        torch.cuda.empty_cache()
    print("   ../modern_triton's fp32 flash kernel: 0.414 ms and 0 MB at "
          "T=1024, 1.503 ms at T=2048.")


def _graph_time(e, ctx, iters=100):
    """Replay one decode step from a captured CUDA graph.

    A decode step here is ~90 kernel launches over a fraction of a millisecond
    of GPU work, and in eager mode every one of them is dispatched by the
    Python interpreter.  Capturing the step into a graph replays exactly the
    same kernels with the host removed, so the difference between the columns
    *is* the launch overhead.  This is a measurement, not a feature: neither
    this engine nor ../modern uses graphs in `generate` (../toolkit does, and
    that is its point)."""
    try:
        step = torch.full((1, 1), 7, dtype=torch.int64, device="cuda")
        for _ in range(5):
            e.forward(step, ctx)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                e.forward(step, ctx)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            e.forward(step, ctx)
        return _time(g.replay, iters)
    except Exception:
        return float("nan")


def bench_decode(e):
    print("\n== decoding: KV cache vs full recompute ==")
    c = e.cfg
    ids = torch.full((1, 256), 5, dtype=torch.int64, device="cuda")
    for ctx in (128, 256):
        e.forward(ids[:, :ctx], 0)
        step = ids[:, :1]
        ms_cached = _time(lambda: e.forward(step, ctx), 50)
        ms_full = _time(lambda: e.forward(ids[:, :ctx], 0), 50)
        print(f"  ctx={ctx:4d} : cached step {ms_cached:6.3f} ms "
              f"({1000.0 / ms_cached:6.0f} tok/s) | full recompute "
              f"{ms_full:7.3f} ms | {ms_full / ms_cached:.1f}x")
        e.forward(ids[:, :ctx], 0)
        ms_graph = _graph_time(e, ctx)
        print(f"             the same cached step, launched from a CUDA graph:"
              f" {ms_graph:6.3f} ms ({1000.0 / ms_graph:6.0f} tok/s) -- "
              f"{ms_cached / ms_graph:.1f}x, all of it host launch overhead")
    D = c.head_dim
    cache_mb = c.n_layers * 2 * c.max_batch * c.n_kv_heads * c.max_seq * D * 4 \
        / 1048576.0
    mha_mb = cache_mb * c.n_heads / c.n_kv_heads
    print(f"  KV cache: {cache_mb:.2f} MB with GQA ({c.n_kv_heads} KV heads) vs "
          f"{mha_mb:.2f} MB with full MHA ({c.n_heads} heads) -- "
          f"{c.n_heads / c.n_kv_heads:.1f}x smaller")


def bench_modes(cfg, use_tc):
    """The same weights, three ways of getting the ops onto the GPU."""
    print("\n== eager vs torch.jit.script vs torch.compile ==")
    print("   prefill is 256 tokens; the decode step is at ctx=256.  The "
          "compile column\n   includes its warm-up separately: inductor "
          "generates and compiles Triton\n   kernels, which is the same work "
          "../modern_triton does at run time and\n   ../modern did in nvcc.")
    T = 256
    prompt = torch.full((1, T), 5, dtype=torch.int64, device="cuda")
    step = prompt[:, :1]
    rows = []
    for mode in ("eager", "jit", "compile"):
        try:
            t0 = time.perf_counter()
            e = Engine(cfg, seed=1234, mode=mode, use_tc=use_tc)
            build = time.perf_counter() - t0
            t0 = time.perf_counter()
            e.forward(prompt, 0)
            e.forward(step, T)
            torch.cuda.synchronize()
            warm = time.perf_counter() - t0
            ms_p = _time(lambda: e.forward(prompt, 0), 20)
            e.forward(prompt, 0)
            ms_d = _time(lambda: e.forward(step, T), 50)
            rows.append((mode, build, warm, ms_p, ms_d))
            del e
            torch.cuda.empty_cache()
        except Exception as ex:                       # inductor is optional
            print(f"  {mode:8}: unavailable ({type(ex).__name__}: {ex})")
    print(f"  {'mode':8} {'build':>8} {'warm-up':>9} {'prefill 256':>13} "
          f"{'decode step':>13} {'tok/s (decode)':>15}")
    for mode, build, warm, ms_p, ms_d in rows:
        print(f"  {mode:8} {build:7.2f}s {warm:8.2f}s {ms_p:10.3f} ms "
              f"{ms_d:10.3f} ms {1000.0 / ms_d:14.0f}")
    if rows:
        base = rows[0]
        for mode, _, _, ms_p, ms_d in rows[1:]:
            print(f"  {mode} vs eager: prefill {base[3] / ms_p:.2f}x, "
                  f"decode {base[4] / ms_d:.2f}x")


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("eager", "jit", "compile"),
                    default="jit", help="how to run the module (default: jit "
                    "= torch.jit.script)")
    ap.add_argument("--tc", action="store_true",
                    help="fp16 projections through torch.autocast")
    ap.add_argument("--tf32", action="store_true",
                    help="fp32 I/O, but run the matmuls on the TF32 tensor "
                    "cores")
    ap.add_argument("--no-bench", action="store_true")
    ap.add_argument("--layers", type=int)
    ap.add_argument("--d-model", type=int)
    ap.add_argument("--heads", type=int)
    ap.add_argument("--kv-heads", type=int)
    args = ap.parse_args()

    cfg = Config()
    for name, val in (("n_layers", args.layers), ("d_model", args.d_model),
                      ("n_heads", args.heads), ("n_kv_heads", args.kv_heads)):
        if val is not None:
            setattr(cfg, name, val)
    _tf32(args.tf32)

    p = torch.cuda.get_device_properties(0)
    print(f"device: {p.name} (sm_{p.major}{p.minor}, "
          f"{p.multi_processor_count} SMs, {p.total_memory / 2**30:.1f} GB)")
    print(f"stack : torch {torch.__version__}")
    prec = ("[fp16 tensor cores, autocast]" if args.tc else
            "[fp32 I/O, TF32 tensor cores]" if args.tf32 else "[fp32]")
    print(f"config: vocab={cfg.vocab} d_model={cfg.d_model} heads={cfg.n_heads} "
          f"kv_heads={cfg.n_kv_heads} d_ff={cfg.d_ff} layers={cfg.n_layers} "
          f"max_seq={cfg.max_seq} {prec}")

    t0 = time.perf_counter()
    e = Engine(cfg, seed=1234, mode=args.mode, use_tc=args.tc)
    print(f"weights: initialised in {time.perf_counter() - t0:.2f} s "
          f"(mode={args.mode})")

    # ---- prefill throughput ----
    T = 256
    gen = torch.Generator(device="cuda").manual_seed(0)
    prompt = torch.randint(0, cfg.vocab, (1, T), generator=gen, device="cuda",
                           dtype=torch.int64)
    t0 = time.perf_counter()
    e.forward(prompt, 0)
    torch.cuda.synchronize()
    warm = time.perf_counter() - t0
    print(f"warm-up: {warm:.2f} s for the first call at this shape "
          + ("(TorchScript profiles the first two calls, then optimises)"
             if args.mode == "jit" else
             "(dynamo traces, inductor compiles)" if args.mode == "compile"
             else "(cuBLAS heuristics + allocator)"))
    _ramp(lambda: e.forward(prompt, 0))
    ms_prefill = _time(lambda: e.forward(prompt, 0), 20)
    print(f"\nprefill {T} tokens : {ms_prefill:.3f} ms "
          f"({T / (ms_prefill * 1e-3):.0f} tok/s)")

    # ---- generation ----
    short = [int(x) for x in prompt[0, :32].cpu()]
    t0 = time.perf_counter()
    e.generate(short, 2, top_k=1, seed=42)
    e.generate(short, 2, top_k=40, temperature=0.8, seed=7)
    print(f"warm-up: + {time.perf_counter() - t0:.2f} s for the generation "
          f"shapes (T=32 prefill, the T=1 decode step)")

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    greedy = e.generate(short, 32, top_k=1, seed=42)
    ms_greedy = (time.perf_counter() - t0) * 1e3
    print(f"greedy decode  : 32 tokens in {ms_greedy:.2f} ms "
          f"({ms_greedy / 32:.2f} ms/token)")
    print("  ids:", " ".join(str(i) for i in greedy[len(short):]))

    sampled = e.generate(short, 32, top_k=40, temperature=0.8, seed=7)
    print("top-k=40 T=0.8 :", " ".join(str(i) for i in sampled[len(short):]))
    print("  (random weights, so the ids are meaningless -- but at this seed\n"
          "   the greedy ids are the *same* ids ../modern_triton emits: same\n"
          "   generator, same draw order, so bitwise the same weights)")

    if not args.no_bench:
        bench_gemm()
        bench_attention()
        bench_decode(e)
        bench_modes(cfg, args.tc)


if __name__ == "__main__":
    main()
