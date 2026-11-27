"""Group-wise asymmetric uniform weight quantizer, real bit packing and byte accounting.

Conventions (fixed for Q1/Q2/Q3):
  * groups of 128 consecutive input columns within each output row (all eligible in_features are multiples of 128);
  * per group: w_min/w_max of the group, scale s = (w_max - w_min) / (2^b - 1) stored as FP16,
    integer zero-point z = clamp(round(-w_min / s), 0, 2^b - 1) stored as one uint8;
  * code q = clamp(round(w / s) + z, 0, 2^b - 1) with round-half-to-even (torch.round); w_hat = s * (q - z);
  * codes packed densely (b bits each, little-endian bit order) into ceil(n*b/8) bytes per tensor.
"""
from __future__ import annotations

import math

import numpy as np
import torch

GROUP = 128
META_BYTES_PER_GROUP = 3  # FP16 scale + uint8 zero-point


def _groups(w, group):
    rows, cols = w.shape
    assert cols % group == 0, (w.shape, group)
    return w.reshape(rows, cols // group, group)


def quant_params(w, bits, group=GROUP):
    g = _groups(w.float(), group)
    wmin, wmax = g.amin(-1, keepdim=True), g.amax(-1, keepdim=True)
    qmax = 2 ** bits - 1
    scale = ((wmax - wmin) / qmax).half().float()  # what is actually stored
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    zero = torch.clamp(torch.round(-wmin / scale), 0, qmax)
    return scale, zero


def quantize(w, bits, group=GROUP):
    """Returns integer codes [rows, cols//group, group], FP16-rounded scales and integer zero-points."""
    scale, zero = quant_params(w, bits, group)
    codes = torch.clamp(torch.round(_groups(w.float(), group) / scale) + zero, 0, 2 ** bits - 1)
    return codes, scale, zero


def dequantize(codes, scale, zero, shape):
    return ((codes - zero) * scale).reshape(shape)


def fake_quant(w, bits, group=GROUP):
    """FP32 reconstruction used for numerical evaluation when no low-bit kernel is available."""
    codes, scale, zero = quantize(w, bits, group)
    return dequantize(codes, scale, zero, w.shape)


def pack_codes(codes, bits):
    """Dense little-endian bit packing of unsigned codes -> uint8 array of ceil(n*bits/8) bytes."""
    flat = codes.reshape(-1).to(torch.int64).cpu().numpy().astype(np.uint64)
    shifts = np.arange(bits, dtype=np.uint64)
    bitplane = ((flat[:, None] >> shifts) & np.uint64(1)).astype(np.uint8).reshape(-1)
    return np.packbits(bitplane, bitorder="little")


def unpack_codes(packed, bits, n):
    bitplane = np.unpackbits(packed, bitorder="little")[: n * bits].reshape(n, bits).astype(np.uint64)
    return (bitplane << np.arange(bits, dtype=np.uint64)).sum(-1)


def packed_bytes(rows, cols, bits, group=GROUP):
    """Serialized bytes of one quantized matrix: packed codes + per-group FP16 scale + uint8 zero-point."""
    n = rows * cols
    groups = rows * math.ceil(cols / group)
    return {"code_bytes": math.ceil(n * bits / 8), "meta_bytes": groups * META_BYTES_PER_GROUP,
            "total_bytes": math.ceil(n * bits / 8) + groups * META_BYTES_PER_GROUP, "weights": n, "bits": bits}


def serialize(w, bits, group=GROUP):
    """Actually pack a matrix (used to verify packed_bytes and round-tripping)."""
    codes, scale, zero = quantize(w, bits, group)
    payload = pack_codes(codes, bits).tobytes()
    meta = scale.half().cpu().numpy().tobytes() + zero.to(torch.uint8).cpu().numpy().tobytes()
    return payload + meta, (codes, scale, zero)


def sparse_bytes(mask):
    """Specified unstructured 16-bit sparse format: 1 mask bit per eligible weight + 16 bits per nonzero,
    byte-aligned per tensor."""
    n = mask.numel()
    nnz = int(mask.sum())
    return {"mask_bytes": math.ceil(n / 8), "value_bytes": 2 * nnz, "total_bytes": math.ceil(n / 8) + 2 * nnz,
            "nonzeros": nnz, "weights": n}
