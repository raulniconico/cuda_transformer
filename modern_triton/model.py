# model.py -- LLaMA-style decoder-only Transformer on the Triton kernels.
#
# Per block (pre-norm, unlike the post-norm 2017 design):
#
#   h   = RMSNorm(residual) * w_attn
#   qkv = h @ W_qkv^T                        (one fused GEMM)
#   q, k, v = split(qkv); RoPE(q), RoPE(k); append k, v to the cache
#   a   = FlashAttention(q, K_cache, V_cache) (causal, grouped-query)
#   residual += a @ W_o^T
#   h   = RMSNorm(residual) * w_ffn          (fused with the add above)
#   gu  = h @ W_gate_up^T                     (one fused GEMM)
#   residual += (SiLU(gate) * up) @ W_down^T
#
# and after the last layer: logits = (RMSNorm(residual) * w_final) @ E^T.
#
# Pre-norm (Xiong et al., ICML 2020) leaves an unobstructed identity path from
# the embeddings to the output, which is what lets deep stacks train without
# the learning-rate warm-up the post-norm design needs.
#
# This is a line-for-line port of ../modern/model.cu.  The layout of every
# tensor, the fusion boundaries, the kernel dispatch rules and the order of
# operations are identical, so a difference in a measurement is a difference
# between the two kernel sets and nothing else.  torch is the allocator here
# and only the allocator: `torch.empty` where model.cu calls `cudaMalloc`.
import math
from dataclasses import dataclass, field

import torch

import kernels as K


@dataclass
class Config:
    vocab: int = 8192
    d_model: int = 512
    n_heads: int = 8
    n_kv_heads: int = 2      # GQA: n_heads must be a multiple of this
    d_ff: int = 1376         # ~ (2/3)*4*d_model, rounded to a multiple of 32
    n_layers: int = 4
    max_seq: int = 512
    max_batch: int = 2
    rope_theta: float = 10000.0
    eps: float = 1e-5
    use_tc: bool = False     # run the projections on fp16 tensor cores
    prec: str = "ieee"       # fp32 tl.dot mode: "ieee" (CUDA cores) or "tf32"
                             # (tensor cores, 19-bit mantissa).  Ignored on the
                             # fp16 path, which is always on the tensor cores.

    @property
    def head_dim(self):
        return self.d_model // self.n_heads

    @property
    def qkv_out(self):
        return (self.n_heads + 2 * self.n_kv_heads) * self.head_dim


@dataclass
class LayerWeights:
    attn_norm: torch.Tensor = None    # [d_model]
    wqkv: torch.Tensor = None         # [(H + 2*Hkv)*D, d_model]  fused QKV
    wo: torch.Tensor = None           # [d_model, d_model]
    ffn_norm: torch.Tensor = None     # [d_model]
    w_gate_up: torch.Tensor = None    # [2*d_ff, d_model]         fused gate+up
    w_down: torch.Tensor = None       # [d_model, d_ff]
    wqkv_h: torch.Tensor = None       # fp16 copies, only when use_tc
    wo_h: torch.Tensor = None
    w_gate_up_h: torch.Tensor = None
    w_down_h: torch.Tensor = None
    k_cache: torch.Tensor = None      # [B, Hkv, max_seq, D]
    v_cache: torch.Tensor = None


class Workspace:
    """Every activation buffer the forward pass can need, allocated once at the
    maximum shape and sliced per call -- the direct equivalent of the `Workspace`
    struct in model.h.  Nothing in `forward` allocates."""

    def __init__(self, cfg, dev):
        BT = cfg.max_batch * cfg.max_seq
        d, dff = cfg.d_model, cfg.d_ff
        f = lambda n: torch.empty(n, device=dev, dtype=torch.float32)
        self.residual = f(BT * d)
        self.h = f(BT * d)
        self.tmp = f(BT * d)
        self.qkv = f(BT * cfg.qkv_out)
        self.q = f(BT * d)
        self.attn = f(BT * d)
        self.merged = f(BT * d)
        self.gate_up = f(BT * 2 * dff)
        self.ff = f(BT * dff)
        self.logits = f(cfg.max_batch * cfg.vocab)
        self.ids = torch.empty(BT, device=dev, dtype=torch.int32)
        self.sample_idx = torch.empty(cfg.max_batch * 64, device=dev,
                                      dtype=torch.int32)
        self.sample_prob = f(cfg.max_batch * 64)
        # flash-decode split-K scratch: (m, l, acc) per (head, split).
        # ../modern keeps these in shared memory because its split is over the
        # warps of one block; here the split is over programs, so the partials
        # have to live in HBM.  8 splits * B*H heads * (2 + D) floats -- 18 KB
        # at this config, against the 32 MB a materialised score matrix costs.
        splits = 8
        nbh = cfg.max_batch * cfg.n_heads * splits
        self.part_m = f(nbh)
        self.part_l = f(nbh)
        self.part_acc = f(nbh * cfg.head_dim)
        self.xh = (torch.empty(BT * max(d, dff), device=dev, dtype=torch.float16)
                   if cfg.use_tc else None)

    @property
    def decode_scratch(self):
        return (self.part_m, self.part_l, self.part_acc)


class Model:
    def __init__(self, cfg: Config, seed: int = 1234, device: str = "cuda"):
        self.cfg = cfg
        self.dev = device
        self.cache_len = 0
        g = torch.Generator(device=device).manual_seed(seed)
        d, D = cfg.d_model, cfg.head_dim
        s_in = math.sqrt(2.0 / d)

        rnd = lambda *shape, std: torch.randn(*shape, generator=g, device=device,
                                              dtype=torch.float32) * std
        half = self._to_half

        self.embed = rnd(cfg.vocab, d, std=0.02)          # tied with the LM head
        self.final_norm = torch.ones(d, device=device)
        self.layers = []
        for _ in range(cfg.n_layers):
            L = LayerWeights(
                attn_norm=torch.ones(d, device=device),
                ffn_norm=torch.ones(d, device=device),
                wqkv=rnd(cfg.qkv_out, d, std=s_in),
                wo=rnd(d, d, std=s_in),
                w_gate_up=rnd(2 * cfg.d_ff, d, std=s_in),
                w_down=rnd(d, cfg.d_ff, std=math.sqrt(2.0 / cfg.d_ff)),
                k_cache=torch.zeros(cfg.max_batch, cfg.n_kv_heads, cfg.max_seq,
                                    D, device=device),
                v_cache=torch.zeros(cfg.max_batch, cfg.n_kv_heads, cfg.max_seq,
                                    D, device=device))
            if cfg.use_tc:
                L.wqkv_h, L.wo_h = half(L.wqkv), half(L.wo)
                L.w_gate_up_h, L.w_down_h = half(L.w_gate_up), half(L.w_down)
            self.layers.append(L)
        self.embed_h = half(self.embed) if cfg.use_tc else None
        self.ws = Workspace(cfg, device)

    @staticmethod
    def _to_half(t):
        """fp32 -> fp16 through this folder's own cast kernel, not `.half()`."""
        out = torch.empty(t.shape, device=t.device, dtype=torch.float16)
        K.cast_to_half(t.reshape(-1), out.reshape(-1))
        return out

    # -----------------------------------------------------------------------
    # y[rows, out_f] = x[rows, in_f] @ W[out_f, in_f]^T
    #
    # Dispatch, in order:
    #   * rows <= 8 (decoding): the GEMV kernel, reading the fp16 weights when
    #     they exist.  A single token makes every projection a weight-streaming
    #     problem, so halving the bytes read is worth more than the tensor
    #     cores, which have no matrix to chew on at M = 1 anyway.
    #   * use_tc: cast the activation to fp16 and run the blocked matmul, whose
    #     `tl.dot` picks the HMMA path from the operand dtype.
    #   * otherwise: the blocked matmul in fp32.
    #
    # Note what is *missing* against ../modern/model.cu: the `tc_shapes_ok(rows,
    # out_f, in_f)` guard, and the silent fp32 fallback behind it.  `wmma`
    # cannot express a partial tile, so that engine can only use its tensor
    # cores when M, N are multiples of 64 and K a multiple of 16; every other
    # shape quietly loses the 3x.  A Triton block is masked on all three axes,
    # so the fast path is available at every shape and there is no fallback to
    # forget about.
    # -----------------------------------------------------------------------
    def _linear(self, x, W, Wh, y):
        if x.shape[0] <= 8:
            return K.gemv(x, Wh if Wh is not None else W, y)
        if self.cfg.use_tc and Wh is not None:
            rows, in_f = x.shape
            xh = self.ws.xh[:rows * in_f].view(rows, in_f)
            K.cast_to_half(x.reshape(-1), xh.reshape(-1))
            return K.sgemm(xh, Wh, y, trans_b=True)
        return K.sgemm(x, W, y, trans_b=True, prec=self.cfg.prec)

    # -----------------------------------------------------------------------
    def forward(self, ids, B, T, pos0):
        """Run T tokens through the stack starting at cache position pos0,
        append their K/V to the cache, and write the logits of the LAST
        position of each sequence into ws.logits.  T == 1 takes the decode
        path."""
        c, w = self.cfg, self.ws
        d, D, H, Hkv = c.d_model, c.head_dim, c.n_heads, c.n_kv_heads
        rows = B * T
        ctx = pos0 + T

        v = lambda buf, *shape: buf[:_prod(shape)].view(*shape)
        residual = v(w.residual, rows, d)
        h = v(w.h, rows, d)
        tmp = v(w.tmp, rows, d)
        qkv = v(w.qkv, rows, c.qkv_out)
        q = v(w.q, B, H, T, D)
        attn = v(w.attn, B, H, T, D)
        merged = v(w.merged, rows, d)
        gate_up = v(w.gate_up, rows, 2 * c.d_ff)
        ff = v(w.ff, rows, c.d_ff)

        K.embedding(ids, self.embed, residual, rows, d)

        for l, L in enumerate(self.layers):
            # ---- attention ----
            if l == 0:
                K.rmsnorm(residual, L.attn_norm, h, c.eps)
            # (for l > 0 the norm was already produced, fused, at the end of
            #  layer l-1)

            self._linear(h, L.wqkv, L.wqkv_h, qkv)
            K.qkv_rope_cache(qkv, q, L.k_cache, L.v_cache, B, T, H, Hkv, D,
                             c.max_seq, pos0, c.rope_theta)
            if T == 1:
                K.flash_decode(v(w.q, B, H, D), L.k_cache, L.v_cache,
                               v(w.attn, B, H, D), B, H, Hkv, ctx, c.max_seq, D,
                               scratch=w.decode_scratch)
            else:
                K.flash_prefill(q, L.k_cache, L.v_cache, attn, B, H, Hkv, T,
                                c.max_seq, D, pos0, prec=c.prec)
            K.merge_heads(attn, merged, B, T, H, D)
            self._linear(merged, L.wo, L.wo_h, tmp)
            # residual += attn_out ; h = RMSNorm(residual) * w_ffn  (one kernel)
            K.add_rmsnorm(residual, tmp, L.ffn_norm, h, c.eps)

            # ---- SwiGLU FFN ----
            self._linear(h, L.w_gate_up, L.w_gate_up_h, gate_up)
            K.swiglu(gate_up, ff, rows, c.d_ff)
            self._linear(ff, L.w_down, L.w_down_h, tmp)
            # residual += ffn_out ; h = RMSNorm(residual) * (next attn | final)
            next_norm = (self.layers[l + 1].attn_norm
                         if l + 1 < c.n_layers else self.final_norm)
            K.add_rmsnorm(residual, tmp, next_norm, h, c.eps)

        # ---- LM head, last position of each sequence only ----
        # Generation never needs the other positions' logits, and skipping them
        # turns a [B*T, vocab] GEMM into B independent [1, vocab] GEMVs.
        logits = v(w.logits, B, c.vocab)
        for b in range(B):
            K.gemv(h[b * T + T - 1].view(1, d), self.embed,
                   logits[b].view(1, c.vocab))
        self.cache_len = ctx
        return logits

    # -----------------------------------------------------------------------
    def generate(self, prompt, max_new, top_k=1, temperature=1.0, seed=42):
        """Autoregressive generation from a prompt (batch 1).  top_k <= 1 is
        greedy; otherwise top-k sampling with temperature, where the GPU
        returns 2k numbers per step and the host draws from them."""
        c, w = self.cfg, self.ws
        rng = torch.Generator().manual_seed(seed)
        out = list(prompt)

        # ---- prefill: the whole prompt in one pass, filling the KV cache ----
        w.ids[:len(prompt)].copy_(torch.tensor(prompt, dtype=torch.int32))
        self.forward(w.ids[:len(prompt)], 1, len(prompt), 0)

        # ---- decode: one token at a time, attending to the cache ----
        for _ in range(max_new):
            logits = w.logits[:c.vocab].view(1, c.vocab)
            if top_k <= 1:
                K.argmax_rows(logits, w.sample_idx, 1, c.vocab)
                nxt = int(w.sample_idx[0].item())
            else:
                probs = w.sample_prob[:top_k].view(1, top_k)
                idx = w.sample_idx[:top_k].view(1, top_k)
                K.topk_softmax(logits, probs, idx, 1, c.vocab, top_k,
                               temperature)
                p = probs[0].cpu()
                i = idx[0].cpu()
                r = torch.rand(1, generator=rng).item()
                acc, nxt = 0.0, int(i[-1])
                for j in range(top_k):
                    acc += float(p[j])
                    if r <= acc:
                        nxt = int(i[j])
                        break
            out.append(nxt)
            if len(out) >= c.max_seq:
                break
            w.ids[0] = nxt
            self.forward(w.ids[:1], 1, 1, self.cache_len)   # T = 1: cached
        return out


def _prod(shape):
    n = 1
    for s in shape:
        n *= s
    return n
