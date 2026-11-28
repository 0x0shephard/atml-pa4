"""Pruning (magnitude, Wanda, 2:4), OWL-style nonuniform allocation, uniform PTQ and AWQ-style scaling."""
from __future__ import annotations

import math

import numpy as np
import torch

from task1_compress.model_utils import GROUPS, LINEAR_GROUP, output_error, sub
from task1_compress.quant import GROUP, fake_quant, packed_bytes, sparse_bytes

# ---------------------------------------------------------------- pruning


def row_zero_counts(rows, zeros):
    """Spread an integer number of zeros over rows: every row prunes k or k+1 weights (exact total)."""
    base, extra = divmod(int(zeros), rows)
    counts = torch.full((rows,), base, dtype=torch.long)
    counts[:extra] += 1
    return counts


def row_mask(score, zeros):
    """Per-output-row unstructured mask that zeroes the lowest-scoring entries of each row."""
    rows, cols = score.shape
    counts = row_zero_counts(rows, zeros).to(score.device)
    order = torch.argsort(score, dim=1, stable=True)
    ranks = torch.empty_like(order)
    ranks.scatter_(1, order, torch.arange(cols, device=score.device).expand(rows, cols))
    return ranks >= counts[:, None]  # True = kept


def nm_mask(score, n=2, m=4):
    """Keep the n highest-scoring weights in every group of m contiguous input channels."""
    rows, cols = score.shape
    g = score.reshape(rows, cols // m, m)
    keep = torch.zeros_like(g, dtype=torch.bool)
    keep.scatter_(2, torch.topk(g, n, dim=2).indices, True)
    return keep.reshape(rows, cols)


def score(kind, weight, stats):
    w = weight.float().abs()
    if kind == "magnitude":
        return w
    if kind in ("wanda", "wanda24"):
        return w * stats.col_norm[None, :]
    raise ValueError(kind)


def integer_allocation(fractions, sizes, total_zeros):
    """Rescale fraction*size to sum to total_zeros, then largest-remainder rounding so the integer zero counts
    sum exactly to total_zeros."""
    raw = np.asarray(fractions, dtype=float) * np.asarray(sizes, dtype=float)
    raw = raw * (total_zeros / raw.sum())
    assert (raw <= np.asarray(sizes)).all(), "rescaled allocation exceeds a unit's size"
    floor = np.floor(raw).astype(np.int64)
    short = int(total_zeros - floor.sum())
    order = np.argsort(-(raw - floor), kind="stable")
    if short >= 0:
        floor[order[:short]] += 1
    else:
        floor[order[::-1][:(-short)]] -= 1
    assert floor.sum() == total_zeros and (floor >= 0).all()
    return floor


def make_prune_block(kind, block_zero_targets, keep_masks=False):
    """compress_block callback. block_zero_targets[i] = exact number of eligible zeros for block i."""
    masks = {}

    def compress(i, block, stats):
        names = [n for g in GROUPS.values() for n in g]
        sizes = [sub(block, n).weight.numel() for n in names]
        fraction = block_zero_targets[i] / sum(sizes)
        zeros = integer_allocation([fraction] * len(names), sizes, block_zero_targets[i])
        rec = {"block": i, "sparsity": block_zero_targets[i] / sum(sizes), "projections": {}}
        for name, z in zip(names, zeros):
            lin = sub(block, name)
            st = stats[LINEAR_GROUP[name]]
            w0 = lin.weight.data.clone()
            s = score(kind, w0, st)
            keep = nm_mask(s) if kind == "wanda24" else row_mask(s, z)
            lin.weight.data.mul_(keep.to(lin.weight.dtype))
            rec["projections"][name] = {
                "zeros": int((~keep).sum()), "weights": keep.numel(),
                "calib_rel_output_error": output_error(w0, lin.weight.data, st.gram) if st.gram is not None else None,
                "sparse_format": sparse_bytes(keep)}
            if keep_masks:
                masks[(i, name)] = keep.cpu()
        return rec

    compress.masks = masks
    return compress


# ---------------------------------------------------------------- OWL-style allocation (P3)


@torch.no_grad()
def outlier_ratios(model, stats_by_block, m_values=(3, 5, 7)):
    """Layerwise outlier distribution (OWL): share of Wanda scores above M x the block-mean score."""
    out = []
    for i, block in enumerate(model.model.layers):
        scores = []
        per_proj = {}
        for name, group in LINEAR_GROUP.items():
            s = score("wanda", sub(block, name).weight, stats_by_block[i][group])
            scores.append(s.reshape(-1))
            per_proj[name] = {"mean": float(s.mean()), "p99": float(torch.quantile(s.reshape(-1)[::97], 0.99))}
        flat = torch.cat(scores)
        mean = flat.mean()
        out.append({"block": i, "ratio": {str(m): float((flat > m * mean).float().mean()) for m in m_values},
                    "projection_scores": per_proj})
    return out


def owl_allocation(ratios, target, lam, lo=0.10, hi=0.85):
    """Higher outlier ratio -> lower sparsity: s_l = target + lam - 2*lam*norm(D_l), then shift (clipped to
    [lo, hi]) so the size-weighted mean (all blocks are equal size) equals the target exactly."""
    d = np.asarray(ratios, dtype=float)
    span = d.max() - d.min()
    norm = (d - d.min()) / span if span > 0 else np.zeros_like(d)
    s = target + lam - 2 * lam * norm
    # bisection on a common shift so that mean(clip(s + c)) == target
    a, b = -1.0, 1.0
    for _ in range(100):
        c = (a + b) / 2
        if np.clip(s + c, lo, hi).mean() > target:
            b = c
        else:
            a = c
    return np.clip(s + (a + b) / 2, lo, hi)


# ---------------------------------------------------------------- quantization (Q1 / Q2 / Q3)

AWQ_GRID = tuple(round(x, 2) for x in np.linspace(0, 1, 11))


def scaled_error(weights, gram, col_scale, bits, row_scales=None):
    """Sum over the group's linears of ||(W_eff - W) X||^2 where W_eff = diag(r) Q(diag(1/r) W diag(s)) diag(1/s)."""
    total = 0.0
    for j, w in enumerate(weights):
        w = w.float()
        r = row_scales[j] if row_scales is not None and row_scales[j] is not None else None
        stored = w * col_scale[None, :]
        if r is not None:
            stored = stored / r[:, None]
        eff = fake_quant(stored, bits) / col_scale[None, :]
        if r is not None:
            eff = eff * r[:, None]
        delta = eff - w
        total += float(((delta @ gram) * delta).sum())
    return total


def awq_scales(abs_mean, alpha):
    s = abs_mean.clamp(min=1e-5) ** alpha
    s = s / (s.max() * s.min()).sqrt()
    return s


def search_alpha(weights, stats, bits, row_scales=None, grid=AWQ_GRID):
    errors = {}
    for alpha in grid:
        s = awq_scales(stats.abs_mean, alpha)
        errors[alpha] = scaled_error(weights, stats.gram, s, bits, row_scales)
    best = min(errors, key=errors.get)
    return best, errors


@torch.no_grad()
def quantize_block(block, stats, bits, awq, alphas=None, check=None):
    """Fake-quantize every eligible projection of one block in place.

    awq=False: plain group-wise asymmetric PTQ (Q1).
    awq=True: AWQ-style per-input-channel scaling searched on calibration activations (grid over alpha in
    s = mean|x|^alpha), with inverse scales folded into the preceding op:
      attn_in (q,k,v) <- input_layernorm.weight;  mlp_in (gate,up) <- post_attention_layernorm.weight;
      down_in (down) <- rows of up_proj.  o_proj is not scaled: with GQA its input channels do not map one-to-one
      onto v_proj outputs (the published AWQ code skips this case too).
    bits: int or {linear name: int or None}; None keeps that projection in FP16 (only used by sensitivity probes
    that quantize one projection group at a time). alphas: optional fixed {group: alpha} (skips the search).
    check: optional (x, kwargs, run_block) used to verify that the folded full-precision rescaling reproduces
    the block output before rounding.
    Returns per-projection calibration errors, chosen alphas, the rescaling check and packed bytes.
    """
    y_ref = check[2](block, check[0], check[1]).float() if check is not None else None
    bit_of = (lambda n: bits[n]) if isinstance(bits, dict) else (lambda n: bits)
    rec = {"alpha": {}, "search": {}, "projections": {}, "rescale_check": {}}
    originals = {n: sub(block, n).weight.data.clone() for names in GROUPS.values() for n in names}
    col_scale = {n: None for n in originals}
    row_scale = {n: None for n in originals}
    if awq:
        plan = [("down_in", ["mlp.down_proj"], "mlp.up_proj", None),
                ("mlp_in", ["mlp.gate_proj", "mlp.up_proj"], None, "post_attention_layernorm"),
                ("attn_in", ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"], None, "input_layernorm")]
        for group, names, prev_linear, prev_norm in plan:
            st = stats[group]
            gb = {bit_of(n) for n in names}
            assert len(gb) == 1, "a scaling group shares one bit width"
            if gb == {None}:  # group stays FP16: no scaling
                continue
            if alphas is not None:
                alpha = alphas[group]
            else:
                alpha, errs = search_alpha([originals[n] for n in names], st, gb.pop(),
                                           [row_scale[n] for n in names])
                rec["search"][group] = errs
            rec["alpha"][group] = alpha
            s = awq_scales(st.abs_mean, alpha)
            for n in names:
                col_scale[n] = s
            if prev_linear:  # fold 1/s into the rows of the preceding linear
                row_scale[prev_linear] = s
            else:
                norm = getattr(block, prev_norm)
                norm.weight.data = (norm.weight.data.float() / s).to(norm.weight.dtype)
    # Rescaling check before rounding: the scaled-but-unquantized weights must reproduce W.
    stored_of = {}
    for n, w in originals.items():
        stored = w.float()
        if col_scale[n] is not None:
            stored = stored * col_scale[n][None, :]
        if row_scale[n] is not None:
            stored = stored / row_scale[n][:, None]
        stored_of[n] = stored
        sub(block, n).weight.data = stored.to(sub(block, n).weight.dtype)
    if check is not None:
        y = check[2](block, check[0], check[1]).float()
        rec["rescale_check"]["block_output_rel_diff"] = float((y - y_ref).norm() / y_ref.norm())
    for n, w in originals.items():
        lin = sub(block, n)
        stored = stored_of[n]
        eff = stored.half().float()
        if col_scale[n] is not None:
            eff = eff / col_scale[n][None, :]
        if row_scale[n] is not None:
            eff = eff * row_scale[n][:, None]
        st = stats[LINEAR_GROUP[n]]
        rec["rescale_check"][n] = output_error(w, eff, st.gram)  # FP16 storage of scaled weights only
        if bit_of(n) is None:  # kept in FP16 (possibly row-scaled to compensate a quantized down_proj)
            rec["projections"][n] = {"bits": None, "calib_rel_output_error": rec["rescale_check"][n]}
            continue
        q = fake_quant(stored, bit_of(n))
        lin.weight.data = q.to(lin.weight.dtype)
        eff_q = q.clone()
        if col_scale[n] is not None:
            eff_q = eff_q / col_scale[n][None, :]
        if row_scale[n] is not None:
            eff_q = eff_q * row_scale[n][:, None]
        rows, cols = w.shape
        rec["projections"][n] = {"bits": bit_of(n), "calib_rel_output_error": output_error(w, eff_q, st.gram),
                                 "packed": packed_bytes(rows, cols, bit_of(n), GROUP)}
    return rec
