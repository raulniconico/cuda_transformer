#!/usr/bin/env python3
# main.py -- demo driver and benchmarks for the Triton Transformer.
#
# The benchmark set mirrors ../modern/main.cu exactly -- same shapes, same
# iteration counts, same printed columns -- so the two engines can be read
# side by side.  Where a number here has no counterpart there, it is because
# Triton makes something cheap to measure that CUDA made expensive to write:
# the TF32 column of the GEMM table and of the attention table are the same
# kernels with one string changed.
import argparse
import time

import torch

import kernels as K
from model import Config, Model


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
    fn()                                   # warm up: compile + autotune
    torch.cuda.synchronize()
    t = Timer()
    t.start()
    for _ in range(iters):
        fn()
    return t.stop() / iters


def bench_gemm():
    print("\n== GEMM: fp32 CUDA cores, TF32 tensor cores, fp16 tensor cores ==")
    print("   (../modern's hand-written register-blocked kernel reaches "
          "~9.0 TFLOP/s here;\n    ../vanilla's shared-memory-tiled kernel "
          "~0.93)")
    for n in (512, 1024, 2048, 4096):
        a = torch.randn(n, n, device="cuda")
        b = torch.randn(n, n, device="cuda")
        c = torch.empty(n, n, device="cuda")
        ah = torch.empty(n, n, device="cuda", dtype=torch.float16)
        bh = torch.empty(n, n, device="cuda", dtype=torch.float16)
        K.cast_to_half(a.reshape(-1), ah.reshape(-1))
        K.cast_to_half(b.reshape(-1), bh.reshape(-1))
        flop = 2.0 * n * n * n

        # A 512^3 fp16 GEMM is ~14 us of kernel; at 10 iterations the timing
        # is dominated by the launch, so the small sizes get more of them.
        iters = {512: 300, 1024: 100, 2048: 20, 4096: 10}[n]
        ms32 = _time(lambda: K.sgemm(a, b, c, trans_b=True, prec="ieee"), iters)
        mstf = _time(lambda: K.sgemm(a, b, c, trans_b=True, prec="tf32"), iters)
        ms16 = _time(lambda: K.sgemm(ah, bh, c, trans_b=True), iters)
        print(f"  {n:5d}^3 : fp32 {ms32:8.3f} ms ({flop / (ms32 * 1e9):6.1f} "
              f"TFLOP/s) | tf32 {mstf:7.3f} ms ({flop / (mstf * 1e9):5.1f}) | "
              f"fp16 {ms16:7.3f} ms ({flop / (ms16 * 1e9):5.1f}) | "
              f"{ms32 / ms16:.2f}x")
        del a, b, c, ah, bh
        torch.cuda.empty_cache()


def bench_attention():
    print("\n== FlashAttention prefill (B=1, H=8, D=64, causal) ==")
    print("   same shapes as ../modern's and ../vanilla's attention benchmarks")
    B, H, D = 1, 8, 64
    for T in (128, 256, 512, 1024, 2048):
        q = torch.zeros(B, H, T, D, device="cuda")
        k = torch.zeros(B, H, T, D, device="cuda")
        v = torch.zeros(B, H, T, D, device="cuda")
        o = torch.empty(B, H, T, D, device="cuda")
        ms = _time(lambda: K.flash_prefill(q, k, v, o, B, H, H, T, T, D, 0), 20)
        ms_tf = _time(lambda: K.flash_prefill(q, k, v, o, B, H, H, T, T, D, 0,
                                              prec="tf32"), 20)
        mat = B * H * T * T * 4 / 1048576.0
        print(f"  T={T:4d} : fp32 {ms:7.3f} ms | tf32 {ms_tf:7.3f} ms   "
              f"scratch = 0 MB (never materialised; "
              f"the unfused form needs {mat:.2f} MB)")
        del q, k, v, o
        torch.cuda.empty_cache()


def _graph_time(m, ctx, iters=100):
    """Replay one decode step from a captured CUDA graph.

    A decode step is 43 kernel launches over ~0.2 ms of GPU work, and every one
    of those launches goes through the Python interpreter -- including, for the
    autotuned kernels, a dict lookup on the config cache.  Capturing the step
    into a CUDA graph replays exactly the same kernels with the host removed,
    so the difference between the two columns *is* the launch overhead.  This
    is a measurement, not a feature: neither this engine nor ../modern uses
    graphs in `generate` (../toolkit does, and that is its point)."""
    try:
        m.ws.ids[0] = 7
        for _ in range(8):
            m.forward(m.ws.ids[:1], 1, 1, ctx)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                m.forward(m.ws.ids[:1], 1, 1, ctx)
        torch.cuda.current_stream().wait_stream(side)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            m.forward(m.ws.ids[:1], 1, 1, ctx)
        return _time(g.replay, iters)
    except Exception:
        return float("nan")


def bench_decode(m):
    print("\n== decoding: KV cache vs full recompute ==")
    c = m.cfg
    ids = torch.full((256,), 5, dtype=torch.int32, device="cuda")
    for ctx in (128, 256):
        m.forward(ids[:ctx], 1, ctx, 0)
        ms_cached = _time(lambda: m.forward(ids[:1], 1, 1, ctx), 50)
        ms_full = _time(lambda: m.forward(ids[:ctx], 1, ctx, 0), 50)
        print(f"  ctx={ctx:4d} : cached step {ms_cached:6.3f} ms "
              f"({1000.0 / ms_cached:6.0f} tok/s) | full recompute "
              f"{ms_full:7.3f} ms | {ms_full / ms_cached:.1f}x")
        m.forward(ids[:ctx], 1, ctx, 0)
        ms_graph = _graph_time(m, ctx)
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tc", action="store_true",
                    help="run the projections on fp16 tensor cores")
    ap.add_argument("--tf32", action="store_true",
                    help="fp32 I/O, but run tl.dot on the TF32 tensor cores")
    ap.add_argument("--no-bench", action="store_true")
    ap.add_argument("--layers", type=int)
    ap.add_argument("--d-model", type=int)
    ap.add_argument("--heads", type=int)
    ap.add_argument("--kv-heads", type=int)
    args = ap.parse_args()

    cfg = Config(use_tc=args.tc, prec="tf32" if args.tf32 else "ieee")
    for name, val in (("n_layers", args.layers), ("d_model", args.d_model),
                      ("n_heads", args.heads), ("n_kv_heads", args.kv_heads)):
        if val is not None:
            setattr(cfg, name, val)

    p = torch.cuda.get_device_properties(0)
    import triton
    print(f"device: {p.name} (sm_{p.major}{p.minor}, "
          f"{p.multi_processor_count} SMs, {p.total_memory / 2**30:.1f} GB)")
    print(f"stack : torch {torch.__version__}, triton {triton.__version__}")
    print(f"config: vocab={cfg.vocab} d_model={cfg.d_model} heads={cfg.n_heads} "
          f"kv_heads={cfg.n_kv_heads} d_ff={cfg.d_ff} layers={cfg.n_layers} "
          f"max_seq={cfg.max_seq} "
          f"{'[fp16 tensor cores]' if cfg.use_tc else
             '[fp32 I/O, TF32 tensor cores]' if cfg.prec == 'tf32' else
             '[fp32]'}")

    t0 = time.perf_counter()
    m = Model(cfg, seed=1234)
    print(f"weights: initialised in {time.perf_counter() - t0:.2f} s")

    # ---- prefill throughput ----
    T = 256
    gen = torch.Generator(device="cuda").manual_seed(0)
    prompt = torch.randint(0, cfg.vocab, (T,), generator=gen, device="cuda",
                           dtype=torch.int32)
    t0 = time.perf_counter()
    m.forward(prompt, 1, T, 0)
    torch.cuda.synchronize()
    print(f"jit    : {time.perf_counter() - t0:.2f} s to compile and autotune "
          f"the whole stack\n         (compiled code is cached in ~/.triton; "
          f"the autotune sweep re-runs every process)")
    ms_prefill = _time(lambda: m.forward(prompt, 1, T, 0), 20)
    print(f"\nprefill {T} tokens : {ms_prefill:.3f} ms "
          f"({T / (ms_prefill * 1e-3):.0f} tok/s)")

    # ---- generation ----
    # Generation touches shapes the prefill benchmark did not: a T=32 prompt,
    # the M=32 projections, and the decode GEMVs.  Each is a fresh autotune
    # sweep and a fresh compile, so the first `generate` measures the JIT and
    # not the engine.  ../modern pays this once, offline, in nvcc.
    short = [int(x) for x in prompt[:32].cpu()]
    t0 = time.perf_counter()
    m.generate(short, 2, top_k=1, seed=42)
    m.generate(short, 2, top_k=40, temperature=0.8, seed=7)
    print(f"jit    : + {time.perf_counter() - t0:.2f} s for the generation "
          f"shapes (T=32 prefill, decode GEMVs, sampling)")

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    greedy = m.generate(short, 32, top_k=1, seed=42)
    ms_greedy = (time.perf_counter() - t0) * 1e3
    print(f"greedy decode  : 32 tokens in {ms_greedy:.2f} ms "
          f"({ms_greedy / 32:.2f} ms/token)")
    print("  ids:", " ".join(str(i) for i in greedy[len(short):]))

    sampled = m.generate(short, 32, top_k=40, temperature=0.8, seed=7)
    print("top-k=40 T=0.8 :", " ".join(str(i) for i in sampled[len(short):]))
    print("  (random weights, so the ids are meaningless -- but greedy is\n"
          "   deterministic while top-k sampling explores, which is the point)")

    if not args.no_bench:
        bench_gemm()
        bench_attention()
        bench_decode(m)


if __name__ == "__main__":
    main()
