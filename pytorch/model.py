# model.py -- the same LLaMA-style decoder-only Transformer as ../modern,
# written the way you would actually write it in PyTorch, then handed to
# `torch.jit.script`.
#
# Per block (pre-norm):
#
#   h        = RMSNorm(residual) * w_attn
#   qkv      = h @ W_qkv^T                          (one fused GEMM)
#   q, k     = RoPE(q), RoPE(k) ; append k, v to the KV cache
#   a        = SDPA(q, K_cache, V_cache)            (causal, grouped-query)
#   residual = residual + a @ W_o^T
#   h        = RMSNorm(residual) * w_ffn
#   residual = residual + (SiLU(gate) * up) @ W_down^T
#
# and after the last block: logits = (RMSNorm(residual) * w_final) @ E^T.
#
# The weights are initialised from the same generator, in the same order, with
# the same shapes and the same standard deviations as ../modern_triton/model.py
# -- so at the same seed the two engines hold *bitwise identical* weights and
# must emit the same greedy tokens.  That is the check that keeps this folder
# honest: it is a re-expression of one model, not a second model.
#
# Three things this file does NOT have, which ../modern and ../modern_triton
# both need:
#
#   * a Workspace.  ../modern preallocates every activation buffer at its
#     maximum shape because a cudaMalloc in the decode loop would show up in
#     the measurement.  The caching allocator does that job here, which is why
#     `forward` can return fresh tensors and still be capturable by a CUDA
#     graph.  The KV cache is still explicit: it is state, not scratch.
#   * the GEMM dispatch rule.  ../modern picks between three kernels on `rows`
#     and `use_tc`, and ../modern_triton keeps that rule verbatim.  Here every
#     projection is `nn.Linear` and cuBLAS picks -- including the M=1 decode
#     case, where it selects a GEMV without being told.  (A different dispatch
#     rule appears instead, in ops.attention: SDPA's backend choice is not
#     free, and getting it wrong costs 57x the memory.  See ops.py.)
#   * a shape guard.  `tc_shapes_ok()` and its silent fp32 fallback have no
#     counterpart: autocast casts whatever it is given.
import math
from dataclasses import dataclass
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

import ops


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

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def qkv_out(self) -> int:
        return (self.n_heads + 2 * self.n_kv_heads) * self.head_dim


class Block(nn.Module):
    """One pre-norm decoder block, with its own slice of the KV cache.

    The cache lives here as a buffer rather than in a central Workspace: it is
    per-layer state, `torch.jit.script` keeps buffers as module attributes it
    can mutate in place, and a buffer has a stable address, which is what CUDA
    graph capture needs.
    """

    def __init__(self, cfg: Config):
        super().__init__()
        d, D = cfg.d_model, cfg.head_dim
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = D
        self.n_rep = cfg.n_heads // cfg.n_kv_heads   # GQA group size
        self.eps = cfg.eps

        # Norms are weights, not modules: RMSNorm is one multiply and the
        # scale is a plain [d] parameter, so nn.RMSNorm would only add a frame.
        self.attn_norm = nn.Parameter(torch.ones(d))
        self.ffn_norm = nn.Parameter(torch.ones(d))
        # One fused GEMM for Q, K and V, and one for gate and up: the same
        # fusion ../modern does, expressed as the shape of a Linear.
        self.wqkv = nn.Linear(d, cfg.qkv_out, bias=False)
        self.wo = nn.Linear(d, d, bias=False)
        self.w_gate_up = nn.Linear(d, 2 * cfg.d_ff, bias=False)
        self.w_down = nn.Linear(cfg.d_ff, d, bias=False)
        self.register_buffer(
            "k_cache", torch.zeros(cfg.max_batch, cfg.n_kv_heads, cfg.max_seq, D))
        self.register_buffer(
            "v_cache", torch.zeros(cfg.max_batch, cfg.n_kv_heads, cfg.max_seq, D))

    def forward(self, residual: torch.Tensor, pos0: int,
                cos: torch.Tensor, sin: torch.Tensor,
                mask: Optional[torch.Tensor], causal: bool) -> torch.Tensor:
        B = residual.size(0)
        T = residual.size(1)
        ctx = pos0 + T

        h = ops.rmsnorm(residual, self.attn_norm, self.eps)
        q = ops.qkv_rope_cache(self.wqkv(h), self.k_cache, self.v_cache,
                               self.n_heads, self.n_kv_heads, self.head_dim,
                               pos0, cos, sin)
        a = ops.attention(q, self.k_cache[:B, :, :ctx],
                          self.v_cache[:B, :, :ctx], mask, causal, self.n_rep)
        # residual += a @ W_o^T ; h = RMSNorm(residual) * w_ffn
        h = ops.add_rmsnorm(residual, self.wo(ops.merge_heads(a)),
                            self.ffn_norm, self.eps)
        residual.add_(self.w_down(ops.swiglu(self.w_gate_up(h))))
        return residual


class Transformer(nn.Module):
    """The stack.  `forward` takes ids [B, T] and the absolute cache position
    of the first of them, and returns the logits of the LAST position of each
    sequence -- generation never needs the others, and skipping them turns a
    [B*T, vocab] GEMM into a [B, vocab] one."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.n_layers = cfg.n_layers
        self.eps = cfg.eps
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = nn.Parameter(torch.ones(cfg.d_model))
        # The LM head is tied to the embedding table, as in ../modern.
        self.embed = nn.Parameter(torch.zeros(cfg.vocab, cfg.d_model))
        # RoPE tables, [max_seq, D/2], built once.  ../modern recomputes
        # __sincosf inside the kernel instead; see ops.rope.
        D = cfg.head_dim
        pos = torch.arange(cfg.max_seq, dtype=torch.float32).unsqueeze(1)
        inv = cfg.rope_theta ** (-2.0 * torch.arange(D // 2,
                                                     dtype=torch.float32) / D)
        ang = pos * inv.unsqueeze(0)
        self.register_buffer("rope_cos", ang.cos())
        self.register_buffer("rope_sin", ang.sin())

    def forward(self, ids: torch.Tensor, pos0: int) -> torch.Tensor:
        T = ids.size(1)
        ctx = pos0 + T
        residual = ops.embedding(ids, self.embed)

        # Three attention regimes, exactly as in ../modern:
        #   T == 1   decoding -- one query against the whole cache, no mask
        #   pos0 == 0 prefill -- square causal, and `is_causal=True` lets SDPA
        #             pick a backend that never builds the mask
        #   pos0 > 0  a prefill that extends a filled cache -- the diagonal is
        #             not where `is_causal` puts it, so build the mask
        mask: Optional[torch.Tensor] = None
        causal = False
        if T > 1:
            if pos0 == 0:
                causal = True
            else:
                mask = ops.causal_mask(T, ctx, ids.device)

        for blk in self.blocks:
            residual = blk(residual, pos0, self.rope_cos, self.rope_sin,
                           mask, causal)

        h = ops.rmsnorm(residual[:, -1], self.final_norm, self.eps)
        return F.linear(h, self.embed)


# ---------------------------------------------------------------------------
# The engine: weight initialisation, the JIT choice, and generation.
#
# `mode` is the whole point of the folder:
#   "eager"   -- the Python interpreter dispatches every op, one at a time
#   "jit"     -- torch.jit.script: the module is compiled to a TorchScript
#                graph, the interpreter leaves the inner loop, and the graph
#                executor runs its fusion passes on the second call
#   "compile" -- torch.compile: dynamo traces to FX, inductor generates and
#                compiles Triton kernels, and the pointwise chains this model
#                is full of actually fuse
# ---------------------------------------------------------------------------
class Engine:
    def __init__(self, cfg: Config, seed: int = 1234, device: str = "cuda",
                 mode: str = "jit", use_tc: bool = False):
        self.cfg = cfg
        self.dev = device
        self.mode = mode
        self.use_tc = use_tc
        self.cache_len = 0

        self.model = Transformer(cfg).to(device)
        _init_weights(self.model, cfg, seed, device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        if mode == "jit":
            self.fwd = torch.jit.script(self.model)
        elif mode == "compile":
            self.fwd = torch.compile(self.model)
        elif mode == "eager":
            self.fwd = self.model
        else:
            raise ValueError(f"unknown mode {mode!r}")
        # `--tc`: fp16 projections through autocast.  This is the counterpart
        # of ../modern's fp16 weight copies + `tc_shapes_ok` + fallback, and of
        # ../modern_triton's `use_tc` dispatch -- one context manager, entered
        # once around the whole run rather than per call, because autocast's
        # weight-cast cache is cleared when the context exits.
        self._autocast = torch.autocast("cuda", dtype=torch.float16,
                                        enabled=use_tc)

    # ---- the two calls the rest of the world makes -------------------------
    def forward(self, ids: torch.Tensor, pos0: int) -> torch.Tensor:
        """ids [B, T] int64 on the device; returns logits [B, vocab]."""
        with self._autocast:
            out = self.fwd(ids, pos0)
        self.cache_len = pos0 + ids.size(1)
        return out

    @torch.inference_mode()
    def generate(self, prompt: List[int], max_new: int, top_k: int = 1,
                 temperature: float = 1.0, seed: int = 42) -> List[int]:
        """Autoregressive generation from a prompt (batch 1).  top_k <= 1 is
        greedy; otherwise top-k sampling with temperature, where the GPU
        returns 2k numbers per step and the host draws from them -- the same
        protocol as ../modern and ../modern_triton, so the token streams are
        comparable."""
        c = self.cfg
        rng = torch.Generator().manual_seed(seed)
        out = list(prompt)

        ids = torch.tensor(prompt, dtype=torch.int64,
                           device=self.dev).unsqueeze(0)
        logits = self.forward(ids, 0)            # prefill: fills the KV cache

        step = torch.empty(1, 1, dtype=torch.int64, device=self.dev)
        for _ in range(max_new):
            if top_k <= 1:
                nxt = int(ops.argmax_rows(logits)[0].item())
            else:
                probs, idx = ops.topk_softmax(logits, top_k, temperature)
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
            step[0, 0] = nxt
            logits = self.forward(step, self.cache_len)   # T = 1: cached
        return out


def _init_weights(model: Transformer, cfg: Config, seed: int, device: str):
    """Draw the weights in exactly the order ../modern_triton/model.py draws
    them -- embed, then (wqkv, wo, w_gate_up, w_down) per layer -- from a
    generator with the same seed.  The norms are ones and consume no numbers.
    Match this order and the two engines hold identical weights; change it and
    the cross-engine token comparison in main.py stops meaning anything."""
    g = torch.Generator(device=device).manual_seed(seed)
    d = cfg.d_model
    s_in = math.sqrt(2.0 / d)

    def rnd(*shape, std: float) -> torch.Tensor:
        return torch.randn(*shape, generator=g, device=device,
                           dtype=torch.float32) * std

    with torch.no_grad():
        model.embed.copy_(rnd(cfg.vocab, d, std=0.02))
        for blk in model.blocks:
            blk.wqkv.weight.copy_(rnd(cfg.qkv_out, d, std=s_in))
            blk.wo.weight.copy_(rnd(d, d, std=s_in))
            blk.w_gate_up.weight.copy_(rnd(2 * cfg.d_ff, d, std=s_in))
            blk.w_down.weight.copy_(rnd(d, cfg.d_ff,
                                        std=math.sqrt(2.0 / cfg.d_ff)))
