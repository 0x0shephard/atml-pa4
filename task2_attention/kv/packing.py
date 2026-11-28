"""Group-wise uniform KV quantization with real bit packing and exact serialized-byte accounting.

Fixed convention for every quantized KV method (C3 layouts, C4 hybrid low-bit part, the INT4 budget reference):
  * group = 64 elements; per group an FP16 scale and an FP16 offset (4 metadata bytes). Zero-point handling: the
    offset is the group minimum stored in FP16 (no integer zero-point); this is fixed for all methods.
  * scale = fp16((max - min) / (2^b - 1)), offset = fp16(min); code q = clamp(round((x - offset) / scale), 0, 2^b - 1)
    with torch.round (round-half-to-even), using the FP16-rounded scale/offset actually stored; a group whose stored
    scale is 0 (constant group) gets q = 0. Reconstruction x_hat = offset + scale * q (computed in FP32, cast FP16).
  * codes are packed densely, little-endian within each byte (first code in the lowest bits): 2 codes/byte at INT4,
    4 codes/byte at INT2. Group payload = 64 b / 8 bytes, so no padding is ever needed.
  * only complete 64-token blocks are quantized; the trailing r = L mod 64 tokens stay FP16 for BOTH K and V and for
    BOTH layouts (the same trailing rule), until later appended tokens complete a group.
Layouts for a cache tensor X[B, H_kv, L, d_h]:
  token-wise   groups run along the feature axis: each (token, head) row of d_h=128 values -> 2 groups of 64.
  channel-wise groups run along the token axis: each (64-token block, head, channel) -> 1 group of 64 tokens (KIVI K).
Both layouts give the same byte count; per stored channel:  floor(L/64) (64 b / 8 + 4) + 2 (L mod 64).
The quantized cache is dequantized to FP16 before the model's ordinary SDPA attention (no low-bit attention kernel).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

GROUP = 64
META_BYTES = 4  # FP16 scale + FP16 offset


def quantize_groups(x, bits):
    """x [..., 64] -> (uint8 codes [..., 64], fp16 scale [...], fp16 offset [...])."""
    x = x.float()
    qmax = 2 ** bits - 1
    lo, hi = x.amin(-1), x.amax(-1)
    scale = ((hi - lo) / qmax).half()
    offset = lo.half()
    s = scale.float()
    s_safe = torch.where(s > 0, s, torch.ones_like(s))
    codes = torch.round((x - offset.float()[..., None]) / s_safe[..., None]).clamp_(0, qmax)
    codes = torch.where(s[..., None] > 0, codes, torch.zeros_like(codes))
    return codes.to(torch.uint8), scale, offset


def dequantize_groups(codes, scale, offset):
    return (offset.float()[..., None] + scale.float()[..., None] * codes.float()).half()


def pack_codes(codes, bits):
    """uint8 codes [..., n] (n divisible by 8 // bits) -> packed uint8 [..., n * bits / 8]."""
    per = 8 // bits
    c = codes.to(torch.int32).reshape(*codes.shape[:-1], codes.shape[-1] // per, per)
    shifts = torch.arange(per, device=codes.device, dtype=torch.int32) * bits
    return (c << shifts).sum(-1).to(torch.uint8)


def unpack_codes(packed, bits):
    per = 8 // bits
    shifts = torch.arange(per, device=packed.device, dtype=torch.int32) * bits
    c = (packed.to(torch.int32)[..., None] >> shifts) & (2 ** bits - 1)
    return c.reshape(*packed.shape[:-1], packed.shape[-1] * per).to(torch.uint8)


@dataclass
class PackedTensor:
    """One serialized cache tensor [B, H, L, d]: packed low-bit codes for the complete 64-token blocks + FP16 tail."""
    layout: str            # "token" or "channel"
    bits: int
    payload: torch.Tensor  # uint8 packed codes
    scale: torch.Tensor    # fp16, one per group
    offset: torch.Tensor   # fp16, one per group
    residual: torch.Tensor # fp16 [B, H, r, d] trailing tokens
    shape: tuple
    dtype: torch.dtype = torch.float16   # working dtype the tensor is restored to (FP16 for the real model)

    def nbytes(self):
        return (self.payload.numel() + 2 * self.scale.numel() + 2 * self.offset.numel()
                + 2 * self.residual.numel())

    def parts(self):
        return {"payload": self.payload.numel(), "metadata": 2 * (self.scale.numel() + self.offset.numel()),
                "fp16_residual": 2 * self.residual.numel()}


def pack(x, bits, layout):
    """Quantize + pack X[B, H, L, d] (complete 64-token blocks only)."""
    Bsz, H, L, d = x.shape
    G = L // GROUP
    body, residual = x[:, :, :G * GROUP], x[:, :, G * GROUP:].half().contiguous()
    if layout == "token":
        assert d % GROUP == 0, "token-wise grouping needs head_dim divisible by 64"
        groups = body.reshape(Bsz, H, G * GROUP, d // GROUP, GROUP)
    elif layout == "channel":
        groups = body.reshape(Bsz, H, G, GROUP, d).transpose(-1, -2)          # [B, H, G, d, 64]
    else:
        raise ValueError(layout)
    codes, scale, offset = quantize_groups(groups, bits)
    return PackedTensor(layout, bits, pack_codes(codes, bits), scale, offset, residual, tuple(x.shape), x.dtype)


def unpack(p):
    """PackedTensor -> FP16 [B, H, L, d] (dequantized body + FP16 residual)."""
    Bsz, H, L, d = p.shape
    G = L // GROUP
    groups = dequantize_groups(unpack_codes(p.payload, p.bits), p.scale, p.offset)
    if p.layout == "token":
        body = groups.reshape(Bsz, H, G * GROUP, d)
    else:
        body = groups.transpose(-1, -2).reshape(Bsz, H, G * GROUP, d)
    return torch.cat([body, p.residual.to(body.device)], dim=2).to(p.dtype)


def fake_quant(x, bits, layout):
    """pack -> unpack round trip (what the model actually sees)."""
    return unpack(pack(x, bits, layout))


def kv_budget_bytes(L, n_layers, n_kv_heads, head_dim, bits, batch=1):
    """KV cache bytes M_b(L) = 2 n_l H_kv d_h [ floor(L/64) (64 b/8 + 4) + 2 (L mod 64) ] per sequence; b=16 -> 4 n_l H_kv d_h L."""
    channels = 2 * n_layers * n_kv_heads * head_dim
    if bits == 16:
        return batch * 2 * channels * L
    return batch * channels * ((L // GROUP) * (GROUP * bits // 8 + META_BYTES) + 2 * (L % GROUP))


def rel_error(x, x_hat):
    x, x_hat = x.float(), x_hat.float()
    return ((x - x_hat).norm() / x.norm().clamp_min(1e-12)).item()
