"""Paired bootstrap confidence intervals."""
from __future__ import annotations

import math

import numpy as np

from common.runtime import SEED


def paired_bootstrap(a, b, n_resamples=2000, seed=SEED, stat=np.mean):
    """CI for stat(b) - stat(a) over paired examples (resample example indices)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert a.shape == b.shape
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_resamples, len(a)))
    diffs = np.array([stat(b[i]) - stat(a[i]) for i in idx])
    point = stat(b) - stat(a)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"diff": float(point), "ci95": [float(lo), float(hi)], "n": int(len(a)), "resamples": n_resamples}


def ppl_from(nll_sum, count):
    return math.exp(float(np.sum(nll_sum)) / float(np.sum(count)))


def paired_ppl_bootstrap(nll_a, nll_b, counts, n_resamples=2000, seed=SEED):
    """Resample whole evaluation windows, recompute pooled token NLL, then exponentiate (as the spec requires)."""
    nll_a, nll_b, counts = (np.asarray(x, dtype=float) for x in (nll_a, nll_b, counts))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(counts), size=(n_resamples, len(counts)))
    ppl = lambda nll, i: np.exp(nll[i].sum(axis=-1) / counts[i].sum(axis=-1))
    diffs = ppl(nll_b, idx) - ppl(nll_a, idx)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"diff": ppl_from(nll_b, counts) - ppl_from(nll_a, counts), "ci95": [float(lo), float(hi)],
            "windows": int(len(counts)), "resamples": n_resamples}
