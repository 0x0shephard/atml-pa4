"""Task 2A attention operators on tensors shaped [B, H, L, d].

Conventions shared by every operator here
  * scores s_ij = q_i . k_j / sqrt(d); causal means key j is allowed for query i only if j <= i.
  * optional boolean `mask` uses the PyTorch SDPA convention: True = may attend, False = blocked. It is combined
    (logical AND) with the causal mask and broadcast to [B, H, L, L].
  * all-masked rows (a query with no allowed key): we DEFINE the output to be exactly 0 and its gradient to be 0
    (softmax over an empty set is replaced by "attend to nothing"). PyTorch SDPA does not promise this; the
    benchmark records what SDPA actually returns.
  * scaling: like SDPA's math path, Q and K are each multiplied by sqrt(1/sqrt(d)) in the input dtype BEFORE the
    QK^T matmul, so FP16 score tiles hold s_ij directly (an unscaled FP16 q.k can overflow 65504 or lose precision
    when |s| is large -- see the extreme-score edge cases).
  * FP16 inputs: QK^T runs in FP16 (FP32 accumulation inside the GPU matmul), scores are upcast to FP32 for the
    softmax statistics (max, normaliser); probabilities are cast back to FP16 for the P.V matmul, as fused kernels
    do. The tiled operator additionally keeps its running output accumulator in FP32. FP32 inputs stay FP32.
    `fp32_scores=True` instead upcasts Q and K before QK^T (scores never rounded to FP16), mimicking the FP32
    accumulators of fused kernels; used in the edge cases to separate FP16 score rounding from the softmax algorithm.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def _allowed(lq, lk, device, causal=True, mask=None, q_offset=0, k_offset=0):
    """Boolean [.., lq, lk] tile of allowed (query, key) pairs for absolute rows q_offset.. and cols k_offset.."""
    allowed = None
    if causal:
        qi = torch.arange(q_offset, q_offset + lq, device=device)[:, None]
        kj = torch.arange(k_offset, k_offset + lk, device=device)[None, :]
        allowed = kj <= qi
    if mask is not None:
        tile = mask[..., q_offset:q_offset + lq, k_offset:k_offset + lk]
        allowed = tile if allowed is None else (allowed & tile)
    return allowed


# ----------------------------------------------------------------------------------------------- A1: dense


def dense_attention(q, k, v, causal=True, mask=None, scale=None, fp32_scores=False):
    """Explicit reference: materialises the full [B, H, L, L] score matrix.

    Stable softmax: subtract the row maximum over *allowed* keys before exp; blocked entries contribute exactly 0.
    """
    scale = scale if scale is not None else 1.0 / math.sqrt(q.shape[-1])
    r = math.sqrt(scale)
    qs, ks = (q.float(), k.float()) if fp32_scores else (q, k)
    s = ((qs * r) @ (ks * r).transpose(-1, -2)).float()               # [B, H, Lq, Lk] scores, upcast to FP32
    allowed = _allowed(q.shape[-2], k.shape[-2], q.device, causal, mask)
    if allowed is not None:
        s = s.masked_fill(~allowed, float("-inf"))
    m = s.amax(dim=-1, keepdim=True)
    m = torch.where(torch.isfinite(m), m, torch.zeros_like(m))       # all-masked row: avoid (-inf) - (-inf)
    p = torch.exp(s - m)                                               # blocked entries: exp(-inf) = 0
    denom = p.sum(dim=-1, keepdim=True)
    p = p / torch.where(denom > 0, denom, torch.ones_like(denom))      # all-masked row -> p = 0 -> output 0
    return p.to(v.dtype) @ v                                           # P cast to the input dtype for PV


def reference_attention(q, k, v, causal=True, mask=None, grad_out=None, chunk=512, dtype=torch.float32):
    """Dense reference evaluated in query-row chunks so long sequences fit in memory.

    Every query row of dense attention is independent, so computing rows in chunks of `chunk` queries is the same
    dense computation (same QK^T, same softmax) without holding the whole L x L matrix. If `grad_out` is given,
    returns (out, dq, dk, dv) using autograd per chunk and accumulating dk/dv.
    """
    q, k, v = (t.detach().to(dtype) for t in (q, k, v))
    L = q.shape[-2]
    outs, dqs = [], []
    dk = torch.zeros_like(k) if grad_out is not None else None
    dv = torch.zeros_like(v) if grad_out is not None else None
    for start in range(0, L, chunk):
        end = min(L, start + chunk)
        kv_end = end if causal else k.shape[-2]
        qc = q[..., start:end, :].clone().requires_grad_(grad_out is not None)
        kc = k[..., :kv_end, :].clone().requires_grad_(grad_out is not None)
        vc = v[..., :kv_end, :].clone().requires_grad_(grad_out is not None)
        sub_mask = None if mask is None else mask[..., start:end, :kv_end]
        # causal offset: build the tile mask with absolute row indices
        allowed = _allowed(end - start, kv_end, q.device, causal, None, q_offset=start)
        if sub_mask is not None:
            allowed = allowed & sub_mask if allowed is not None else sub_mask
        with torch.set_grad_enabled(grad_out is not None):
            oc = dense_attention(qc, kc, vc, causal=False, mask=allowed)
            if grad_out is not None:
                gq, gk, gv = torch.autograd.grad(oc, (qc, kc, vc), grad_out[..., start:end, :].to(dtype))
                dqs.append(gq)
                dk[..., :kv_end, :] += gk
                dv[..., :kv_end, :] += gv
        outs.append(oc.detach())
    out = torch.cat(outs, dim=-2)
    if grad_out is None:
        return out
    return out, torch.cat(dqs, dim=-2), dk, dv


# ----------------------------------------------------------------------------------------------- A2: tiled


def _prescaled(q, k, scale, fp32_scores):
    """Q and K multiplied by sqrt(scale) (optionally upcast first); used only to form score tiles."""
    if fp32_scores:
        q, k = q.float(), k.float()
    return q * math.sqrt(scale), k * math.sqrt(scale)


def _tiled_forward(q, k, v, causal, mask, scale, block_q, block_k, fp32_scores=False):
    """Online-softmax forward. Never forms more than a [B, H, block_q, block_k] score tile.

    Returns the output and the per-row log-sum-exp (FP32), which the exact tiled backward re-uses.
    Running state per query tile: m (row max), l (normaliser), o (unnormalised FP32 accumulator):
        m' = max(m, max_j s_j);  l' = e^(m-m') l + sum_j e^(s_j-m');  o' = e^(m-m') o + sum_j e^(s_j-m') v_j.
    """
    B, H, L, d = q.shape
    Lk = k.shape[-2]
    qs_all, ks_all = _prescaled(q, k, scale, fp32_scores)              # pre-scaled copies used only for scores
    out = torch.empty(B, H, L, d, device=q.device, dtype=torch.float32)
    lse = torch.empty(B, H, L, device=q.device, dtype=torch.float32)
    for qs in range(0, L, block_q):
        qe = min(L, qs + block_q)
        qt = qs_all[..., qs:qe, :]
        m = torch.full((B, H, qe - qs, 1), float("-inf"), device=q.device)
        l = torch.zeros(B, H, qe - qs, 1, device=q.device)
        o = torch.zeros(B, H, qe - qs, d, device=q.device)
        k_stop = min(Lk, qe) if causal else Lk                 # causal: tiles right of the diagonal are skipped
        for ks in range(0, k_stop, block_k):
            ke = min(k_stop, ks + block_k)
            s = (qt @ ks_all[..., ks:ke, :].transpose(-1, -2)).float()
            needs_mask = mask is not None or (causal and ke - 1 > qs)   # only diagonal tiles need the causal mask
            if needs_mask:
                allowed = _allowed(qe - qs, ke - ks, q.device, causal, mask, qs, ks)
                s = s.masked_fill(~allowed, float("-inf"))
            m_new = torch.maximum(m, s.amax(dim=-1, keepdim=True))
            m_safe = torch.where(torch.isfinite(m_new), m_new, torch.zeros_like(m_new))
            alpha = torch.exp(m - m_safe)                     # rescales the old state; exp(-inf)=0 on first tile
            p = torch.exp(s - m_safe)
            l = alpha * l + p.sum(dim=-1, keepdim=True)
            o = alpha * o + (p.to(v.dtype) @ v[..., ks:ke, :]).float()
            m = m_new
        out[..., qs:qe, :] = torch.where(l > 0, o / torch.where(l > 0, l, torch.ones_like(l)), torch.zeros_like(o))
        m_fin = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
        lse[..., qs:qe] = torch.where(l > 0, m_fin + torch.log(torch.where(l > 0, l, torch.ones_like(l))),
                                      torch.full_like(l, float("inf"))).squeeze(-1)   # inf marks all-masked rows
    return out.to(q.dtype), lse


def _tiled_backward(q, k, v, out, lse, dout, causal, mask, scale, block_q, block_k, fp32_scores=False):
    """Exact tiled backward (FlashAttention-style recomputation, still in Python).

    Only O(L d) state is stored by the forward (output + log-sum-exp). Per tile: p = exp(s - lse),
    dv += p^T dO, dp = dO V^T, ds = p (dp - D) with D_i = sum_c dO_ic O_ic, dq += ds K scale, dk += ds^T Q scale.
    """
    B, H, L, d = q.shape
    Lk = k.shape[-2]
    dq = torch.zeros(B, H, L, d, device=q.device, dtype=torch.float32)
    dk = torch.zeros(B, H, Lk, d, device=q.device, dtype=torch.float32)
    dv = torch.zeros(B, H, Lk, d, device=q.device, dtype=torch.float32)
    D = (dout.float() * out.float()).sum(-1, keepdim=True)
    qs_all, ks_all = _prescaled(q, k, scale, fp32_scores)              # same score computation as the forward
    for qs in range(0, L, block_q):
        qe = min(L, qs + block_q)
        qt, dot = q[..., qs:qe, :], dout[..., qs:qe, :].float()
        lse_t = lse[..., qs:qe, None]
        k_stop = min(Lk, qe) if causal else Lk
        for ks in range(0, k_stop, block_k):
            ke = min(k_stop, ks + block_k)
            kt, vt = k[..., ks:ke, :], v[..., ks:ke, :]
            s = (qs_all[..., qs:qe, :] @ ks_all[..., ks:ke, :].transpose(-1, -2)).float()
            if mask is not None or (causal and ke - 1 > qs):
                s = s.masked_fill(~_allowed(qe - qs, ke - ks, q.device, causal, mask, qs, ks), float("-inf"))
            p = torch.exp(s - lse_t)                           # all-masked rows: lse=inf -> p=0 -> zero gradient
            dv[..., ks:ke, :] += p.transpose(-1, -2) @ dot
            dp = dot @ vt.float().transpose(-1, -2)
            ds = p * (dp - D[..., qs:qe, :])
            dq[..., qs:qe, :] += (ds @ kt.float()) * scale
            dk[..., ks:ke, :] += (ds.transpose(-1, -2) @ qt.float()) * scale
    return dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype)


class _TiledAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, causal, mask, scale, block_q, block_k, fp32_scores):
        out, lse = _tiled_forward(q, k, v, causal, mask, scale, block_q, block_k, fp32_scores)
        ctx.save_for_backward(q, k, v, out, lse)
        ctx.cfg = (causal, mask, scale, block_q, block_k, fp32_scores)
        return out

    @staticmethod
    def backward(ctx, dout):
        q, k, v, out, lse = ctx.saved_tensors
        dq, dk, dv = _tiled_backward(q, k, v, out, lse, dout, *ctx.cfg)
        return dq, dk, dv, None, None, None, None, None, None


def tiled_attention(q, k, v, causal=True, mask=None, scale=None, block_q=128, block_k=128, backward="recompute",
                    fp32_scores=False):
    """Exact online-softmax attention with configurable tiles.

    backward="recompute": custom autograd.Function; forward saves only Q, K, V, O and the FP32 log-sum-exp and the
        backward recomputes score tiles (O(L d) saved state, Python loops, NOT a fused FlashAttention kernel).
    backward="autograd": the same forward loop run under ordinary autograd, which stores every score/probability
        tile it creates (about L^2/2 entries per head for causal attention) -- kept to measure that storage cost.
    """
    scale = scale if scale is not None else 1.0 / math.sqrt(q.shape[-1])
    if backward == "autograd" or not torch.is_grad_enabled() or not any(t.requires_grad for t in (q, k, v)):
        return _tiled_forward(q, k, v, causal, mask, scale, block_q, block_k, fp32_scores)[0]
    if backward != "recompute":
        raise ValueError(backward)
    return _TiledAttention.apply(q, k, v, causal, mask, scale, block_q, block_k, fp32_scores)


# ----------------------------------------------------------------------------------------------- A3: SDPA


def sdpa_attention(q, k, v, causal=True, mask=None, scale=None):
    """torch.nn.functional.scaled_dot_product_attention; PyTorch picks the backend unless forced by sdpa_kernel.

    With a mask we pass is_causal=False and the AND of the causal and user masks (SDPA forbids both together).
    """
    if mask is None:
        return F.scaled_dot_product_attention(q, k, v, is_causal=causal, scale=scale)
    allowed = _allowed(q.shape[-2], k.shape[-2], q.device, causal, mask)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=allowed, scale=scale)


IMPLEMENTATIONS = {"dense": dense_attention, "tiled": tiled_attention,
                   "tiled_autograd": lambda *a, **kw: tiled_attention(*a, backward="autograd", **kw),
                   "sdpa": sdpa_attention}


def score_matrix_bytes(B, H, L, bytes_per=4):
    """Bytes of one materialised dense causal score matrix (what dense attention allocates, per tensor)."""
    return B * H * L * L * bytes_per
