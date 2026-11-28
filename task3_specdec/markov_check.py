"""Step 1: validate the exact speculative sampler before any timing.

1. Toy multi-step Markov check. Target and draft are position-dependent first-order Markov chains over 3 symbols,
   sequences of length 3 (27 joint sequences, probabilities computed exactly). 100,000 fixed-seed sequences are
   drawn through the SAME accept_reject / finalize_round code as the HF sampler (vectorised over sequences), for
   several proposal lengths (gamma=1 exercises one-token rounds, gamma=4 > length exercises budget truncation of
   fully accepted rounds). Pearson chi-square over all joint sequences (every expected count >= 10) must NOT reject
   at p < 0.01. Negative control: the residual is replaced by p; it MUST be rejected at p < 0.01.
   An EOS variant (symbol 2 = EOS, 15 variable-length sequences) checks stopping.
2. HF plumbing check: tiny random Qwen2 target/draft with a 6-token vocabulary (token 5 = EOS), 2 new tokens; the
   exact joint law is computed from full forwards and compared with speculative_generate samples (chi-square, rare
   cells pooled to expected >= 10).
3. Cache checks on a real (or, with --quick / TASK3_TINY, tiny) model: split-prefill equivalence, cache rollback /
   cache-position consistency against a fresh full forward, sampler-internal target log-probs against a fresh full
   forward, identical-draft (always accept + bonus) path, and EOS stopping.

python -m task3_specdec.markov_check [--quick]
"""
from __future__ import annotations

import argparse
import math
import time

import numpy as np
import torch
from scipy.stats import chisquare

from common.io import write_json
from common.runtime import device, provenance
from task3_specdec.data import write_rows, load_role, load_tok, chat_ids, eos_ids, out_dirs, tiny_mode, role_record
from task3_specdec.sampler import (accept_reject, finalize_round, positive_residual, probs_from_logits,
                                   speculative_generate, target_only_generate)

V, L, BOS = 3, 3, 3
N_SAMPLES = 100_000
ALPHA = 0.01


# ---------------------------------------------------------------- toy chains


def toy_tables(seed, floor=0.12):
    """[L, V+1, V] transition table: row (position t, previous symbol or BOS) -> distribution of symbol t."""
    rng = np.random.default_rng(seed)
    t = rng.dirichlet(np.ones(V) * 1.5, size=(L, V + 1))
    t = (t + floor) / (t + floor).sum(-1, keepdims=True)
    return torch.tensor(t, dtype=torch.float64)


def joint_law(P, eos=None):
    """Exact probability of every complete sequence (length L, or ending at the first EOS)."""
    law = {}

    def rec(prefix, prob):
        if len(prefix) == L or (eos is not None and prefix and prefix[-1] == eos):
            law[tuple(prefix)] = prob
            return
        prev = prefix[-1] if prefix else BOS
        for s in range(V):
            rec(prefix + [s], prob * float(P[len(prefix), prev, s]))
    rec([], 1.0)
    return law


def _row(table, pos, prev):
    return table[min(pos, L - 1)][prev]


def toy_speculative(P, Q, n, gamma, seed, residual_fn=positive_residual, eos=None):
    """n sequences of the toy chain via speculative rounds; returns list of tuples and round statistics."""
    gen = torch.Generator().manual_seed(seed)
    eos_set = set() if eos is None else {eos}
    seqs = [[] for _ in range(n)]
    active = np.arange(n)
    stats = {"rounds": 0, "accepted": 0, "examined": 0, "proposed": 0, "bonus": 0, "truncated": 0}
    while len(active):
        lengths = np.array([len(seqs[i]) for i in active])
        still = []
        for t in np.unique(lengths):
            idx = active[lengths == t]
            remaining = L - int(t)
            g = min(gamma, remaining)
            prev = torch.tensor([seqs[i][-1] if t > 0 else BOS for i in idx])
            drafts, qs, ps, cur = [], [], [], prev
            for i in range(g):
                q = _row(Q, t + i, cur)
                d = torch.multinomial(q, 1, generator=gen).squeeze(-1)
                qs.append(q)
                drafts.append(d)
                cur = d
            for i in range(g + 1):
                ps.append(_row(P, t + i, prev if i == 0 else drafts[i - 1]))
            D, Qb, Pb = torch.stack(drafts, 1), torch.stack(qs, 1), torch.stack(ps, 1)
            nacc, nxt, bonus = accept_reject(Pb, Qb, D, gen, residual_fn)
            D, nacc, nxt = D.tolist(), nacc.tolist(), nxt.tolist()
            for j, i in enumerate(idx):
                emitted, stop = finalize_round(D[j], nacc[j], nxt[j], remaining, eos_set)
                seqs[i].extend(emitted)
                stats["truncated"] += nacc[j] + 1 - len(emitted)
                if stop is None:
                    still.append(i)
            stats["rounds"] += len(idx)
            stats["accepted"] += sum(nacc)
            stats["examined"] += sum(a + 1 if a < g else g for a in nacc)
            stats["proposed"] += g * len(idx)
            stats["bonus"] += int(bonus.sum())
        active = np.array(sorted(still), dtype=int)
    return [tuple(s) for s in seqs], stats


def toy_target_only(P, n, seed, eos=None):
    gen = torch.Generator().manual_seed(seed)
    seqs = [[] for _ in range(n)]
    alive = list(range(n))
    for t in range(L):
        if not alive:
            break
        prev = torch.tensor([seqs[i][-1] if t else BOS for i in alive])
        s = torch.multinomial(_row(P, t, prev), 1, generator=gen).squeeze(-1).tolist()
        for i, x in zip(alive, s):
            seqs[i].append(x)
        alive = [i for i in alive if eos is None or seqs[i][-1] != eos]
    return [tuple(s) for s in seqs]


def chi_square(samples, law, min_expected=10.0, pool=False):
    """Pearson chi-square of sample counts against the exact law over all sequences (optionally pooling rare
    cells into one bin so every expected count is >= min_expected)."""
    n = len(samples)
    counts = {k: 0 for k in law}
    for s in samples:
        counts[s] += 1          # KeyError would mean an impossible sequence was produced
    keys = sorted(law, key=lambda k: -law[k])
    obs = np.array([counts[k] for k in keys], dtype=float)
    exp = np.array([law[k] for k in keys])
    exp = exp / exp.sum() * n       # removes float rounding of the exact law (|1 - sum| ~ 1e-8)
    pooled = 0
    if pool:
        rare = exp < min_expected
        if rare.any():
            pooled = int(rare.sum())
            obs = np.append(obs[~rare], obs[rare].sum())
            exp = np.append(exp[~rare], exp[rare].sum())
            # The pooled bin can itself fall short: keep merging in the smallest remaining cell.
            while exp[-1] < min_expected and len(exp) > 2:
                j = int(np.argmin(exp[:-1]))
                obs[-1] += obs[j]
                exp[-1] += exp[j]
                obs, exp = np.delete(obs, j), np.delete(exp, j)
                pooled += 1
    assert exp.min() >= min_expected, f"expected count {exp.min():.2f} < {min_expected}"
    stat, pval = chisquare(obs, exp)
    table = [{"sequence": list(k), "exact_prob": law[k], "empirical_freq": counts[k] / n, "count": counts[k],
              "expected_count": law[k] * n} for k in keys]
    return {"chi2": float(stat), "dof": len(obs) - 1, "p_value": float(pval), "n": n, "cells": len(obs),
            "pooled_rare_cells": pooled, "min_expected": float(exp.min()), "table": table}


def first_step_marginal(samples):
    c = np.bincount([s[0] for s in samples], minlength=V)
    return (c / c.sum()).tolist()


def run_toy(n=N_SAMPLES, gammas=(1, 2, 3, 4), seed=6304):
    P, Q = toy_tables(seed), toy_tables(seed + 1)
    law = joint_law(P)
    tv_rows = [0.5 * float((P[t, s] - Q[t, s]).abs().sum()) for t in range(L) for s in range(V + 1)]
    out = {"vocab": V, "length": L, "n_samples": n, "alpha": ALPHA, "target_table": P.tolist(),
           "draft_table": Q.tolist(), "mean_rowwise_tv": float(np.mean(tv_rows)),
           "exact_first_step_marginal": P[0, BOS].tolist(), "runs": {}}
    for g in gammas:
        samples, stats = toy_speculative(P, Q, n, g, seed + 100 + g)
        res = chi_square(samples, law)
        out["runs"][f"spec_gamma{g}"] = {**res, "round_stats": stats, "empirical_first_step":
                                         first_step_marginal(samples), "pass": res["p_value"] >= ALPHA}
    res = chi_square(toy_target_only(P, n, seed + 7), law)
    out["runs"]["target_only"] = {**res, "pass": res["p_value"] >= ALPHA}
    draft_law = joint_law(Q)
    res = chi_square(toy_target_only(Q, n, seed + 8), law)
    out["runs"]["draft_only_vs_target_law"] = {**res, "rejected": res["p_value"] < ALPHA}
    for g in (2, 4):
        samples, stats = toy_speculative(P, Q, n, g, seed + 200 + g, residual_fn=lambda p, q: p)
        res = chi_square(samples, law)
        out["runs"][f"negative_control_residual_is_p_gamma{g}"] = {
            **res, "round_stats": stats, "empirical_first_step": first_step_marginal(samples),
            "rejected": res["p_value"] < ALPHA}
    # EOS variant: symbol 2 terminates the sequence
    eos_law = joint_law(P, eos=2)
    samples, stats = toy_speculative(P, Q, n, 3, seed + 300, eos=2)
    res = chi_square(samples, eos_law)
    out["runs"]["spec_gamma3_eos"] = {**res, "round_stats": stats, "pass": res["p_value"] >= ALPHA,
                                      "no_token_after_eos": all(2 not in s[:-1] for s in samples)}
    out["draft_joint_law_tv_to_target"] = 0.5 * sum(abs(law[k] - draft_law[k]) for k in law)
    out["all_pass"] = (all(v["pass"] for k, v in out["runs"].items() if "pass" in v)
                       and all(v["rejected"] for k, v in out["runs"].items() if "rejected" in v)
                       and out["runs"]["spec_gamma3_eos"]["no_token_after_eos"])
    return out


# ---------------------------------------------------------------- HF plumbing on a tiny 6-token model


def tiny_pair(vocab=6):
    from task3_specdec.data import tiny_model
    return tiny_model(11, vocab, 0.08).eval(), tiny_model(12, vocab, 0.08).eval()


@torch.no_grad()
def hf_exact_law(target, prompt, new_tokens, eos, vocab):
    law = {}

    def rec(seq, prob):
        if len(seq) == new_tokens or (seq and seq[-1] in eos):
            law[tuple(seq)] = prob
            return
        p = probs_from_logits(target(torch.tensor([prompt + seq])).logits[0, -1]).double()
        for s in range(vocab):
            rec(seq + [s], prob * float(p[s]))
    rec([], 1.0)
    return law


def run_hf_tiny(n=6000, gamma=2, seed=6304):
    target, draft = tiny_pair()
    prompt, eos = [0, 1, 2, 3], {5}
    law = hf_exact_law(target, prompt, 2, eos, 6)
    gen = torch.Generator().manual_seed(seed)
    samples, acc, exam = [], 0, 0
    for _ in range(n):
        g = speculative_generate(target, draft, prompt, gamma, 2, eos, gen, timing=False)
        samples.append(tuple(g.tokens))
        acc += sum(r["accepted"] for r in g.rounds)
        exam += sum(r["examined"] for r in g.rounds)
    res = chi_square(samples, law, pool=True)
    return {**res, "gamma": gamma, "new_tokens": 2, "eos": sorted(eos), "accept_per_examined": acc / exam,
            "pass": res["p_value"] >= ALPHA}


# ---------------------------------------------------------------- cache checks


def _probs(model, ids):
    return probs_from_logits(model(input_ids=torch.as_tensor([ids], device=next(model.parameters()).device))
                             .logits[0])


@torch.inference_mode()
def split_prefill_check(model, ids, k):
    """Logits of a full forward == prefill(ids[:k]) followed by chunks of 1, 3 and the rest."""
    from transformers import DynamicCache
    dev = next(model.parameters()).device
    full = _probs(model, ids)
    cache, parts, pos = DynamicCache(), [], 0
    for size in (k, 1, 3, len(ids)):
        chunk = ids[pos:pos + size]
        if not chunk:
            break
        parts.append(model(input_ids=torch.tensor([chunk], device=dev), past_key_values=cache, use_cache=True)
                     .logits[0])
        pos += len(chunk)
    split = probs_from_logits(torch.cat(parts))
    return {"max_abs_prob_diff": float((full - split).abs().max()), "argmax_agree": bool(
        (full.argmax(-1) == split.argmax(-1)).all()), "cache_len": cache.get_seq_length(), "len": len(ids)}


@torch.inference_mode()
def rollback_check(model, ids, k, speculated=5, keep=2, alt=(7, 8, 9)):
    """Advance the cache by `speculated` tokens, crop back to k+keep, continue with different tokens; compare with
    a fresh full forward over the corrected sequence (catches stale entries and wrong cache positions)."""
    from transformers import DynamicCache
    dev = next(model.parameters()).device
    cache = DynamicCache()
    model(input_ids=torch.tensor([ids[:k]], device=dev), past_key_values=cache, use_cache=True)
    model(input_ids=torch.tensor([ids[k:k + speculated]], device=dev), past_key_values=cache, use_cache=True)
    before = cache.get_seq_length()
    cache.crop(k + keep)
    after = cache.get_seq_length()
    cache.crop(k + keep + 10)          # cropping to a longer length must be a no-op
    alt = list(alt)
    cont = model(input_ids=torch.tensor([alt], device=dev), past_key_values=cache, use_cache=True).logits[0]
    fresh = _probs(model, ids[:k + keep] + alt)[-len(alt):]
    diff = float((probs_from_logits(cont) - fresh).abs().max())
    return {"cache_len_before": before, "cache_len_after_crop": after, "expected_after_crop": k + keep,
            "cache_len_final": cache.get_seq_length(), "expected_final": k + keep + len(alt),
            "max_abs_prob_diff": diff}


@torch.inference_mode()
def sampler_logp_check(target, draft, prompt, gamma, max_new, seed):
    """Target log-probs used inside speculative_generate == log-probs from a fresh full forward."""
    gen = torch.Generator(device=next(target.parameters()).device).manual_seed(seed)
    out = speculative_generate(target, draft, prompt, gamma, max_new, set(), gen, timing=False, debug=True)
    full = _probs(target, prompt + out.tokens)[len(prompt) - 1:-1]
    ref = torch.log(full[torch.arange(len(out.tokens)), torch.tensor(out.tokens, device=full.device)])
    diff = (ref.cpu() - torch.tensor(out.target_logp)).abs()
    return {"tokens": len(out.tokens), "rounds": len(out.rounds), "max_abs_logp_diff": float(diff.max()),
            "median_abs_logp_diff": float(diff.median()),
            "accept_per_examined": sum(r["accepted"] for r in out.rounds) / sum(r["examined"] for r in out.rounds)}


@torch.inference_mode()
def identical_draft_check(model, prompt, gamma, max_new, seed, strict=True):
    """Draft == target: every proposal must be accepted, every untruncated round ends with a bonus token and the
    number of target passes is ceil(max_new / (gamma + 1)). In FP16 the one-token draft pass and the multi-token
    verification pass differ by rounding, so a rare rejection is possible; non-strict mode requires >= 90%."""
    gen = torch.Generator(device=next(model.parameters()).device).manual_seed(seed)
    out = speculative_generate(model, model, prompt, gamma, max_new, set(), gen, timing=False)
    rate = sum(r["accepted"] for r in out.rounds) / sum(r["proposed"] for r in out.rounds)
    expected = math.ceil(max_new / (gamma + 1))
    exact = rate == 1.0 and out.target_passes == expected and len(out.tokens) == max_new
    return {"tokens": len(out.tokens), "accept_per_proposed": rate, "bonus_rounds": sum(r["bonus"] for r in out.rounds),
            "rounds": len(out.rounds), "target_passes": out.target_passes, "expected_passes": expected,
            "ok": exact if strict else (rate >= 0.9 and len(out.tokens) == max_new)}


@torch.inference_mode()
def eos_check(target, draft, prompt, gamma, seed):
    """With every token declared EOS both samplers must stop after exactly one token."""
    dev = next(target.parameters()).device
    vocab = target.config.vocab_size
    everything = set(range(vocab))
    spec = speculative_generate(target, draft, prompt, gamma, 16, everything,
                                torch.Generator(device=dev).manual_seed(seed), timing=False)
    base = target_only_generate(target, prompt, 16, everything, torch.Generator(device=dev).manual_seed(seed),
                                timing=False)
    # Also: a normal run with real EOS ids never emits a token after the first EOS
    return {"spec_tokens": len(spec.tokens), "spec_stop": spec.stop_reason, "target_tokens": len(base.tokens),
            "target_stop": base.stop_reason,
            "ok": len(spec.tokens) == 1 and len(base.tokens) == 1 and spec.stop_reason == base.stop_reason == "eos"}


def cache_suite(target, draft, prompt, tol):
    ids = prompt + list(range(100, 116))
    k = len(prompt)
    res = {"split_prefill_target": split_prefill_check(target, ids, k),
           "split_prefill_draft": split_prefill_check(draft, ids, k),
           "rollback_target": rollback_check(target, ids, k),
           "rollback_draft": rollback_check(draft, ids, k),
           "sampler_logp_gamma2": sampler_logp_check(target, draft, prompt, 2, 24, 1),
           "sampler_logp_gamma4": sampler_logp_check(target, draft, prompt, 4, 23, 2),
           "identical_draft_gamma4": identical_draft_check(target, prompt, 4, 20, 3, strict=tol < 1e-3),
           "eos": eos_check(target, draft, prompt, 3, 4), "tolerance_prob": tol}
    strict = tol < 1e-3     # FP32; in FP16 near-ties may flip an argmax between kernels, so only probs are bounded
    ok = all(res[k]["max_abs_prob_diff"] < tol and (res[k]["argmax_agree"] or not strict)
             for k in ("split_prefill_target", "split_prefill_draft"))
    ok &= all(res[k]["max_abs_prob_diff"] < tol and res[k]["cache_len_after_crop"] == res[k]["expected_after_crop"]
              and res[k]["cache_len_final"] == res[k]["expected_final"] for k in ("rollback_target", "rollback_draft"))
    ok &= res["identical_draft_gamma4"]["ok"] and res["eos"]["ok"]
    ok &= all(res[k]["max_abs_logp_diff"] < (1e-3 if strict else 0.15)
              for k in ("sampler_logp_gamma2", "sampler_logp_gamma4"))
    res["all_pass"] = bool(ok)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="smoke: 5,000 toy samples, tiny models for cache tests")
    args = ap.parse_args()
    res_dir, _ = out_dirs(args.quick)
    out = res_dir / "markov_check"
    if (out / "summary.json").exists():
        print("skip markov_check (done)")
        return
    t0 = time.time()
    n = 5000 if args.quick else N_SAMPLES
    toy = run_toy(n)
    hf = run_hf_tiny(600 if args.quick else 6000)
    if args.quick or tiny_mode():
        from task3_specdec.data import tiny_model
        target, draft = tiny_model(1).eval(), tiny_model(2).eval()
        prompt, models = list(range(20, 60)), {"tiny": True}
    else:
        dev = device()
        target, draft = load_role("target", dev), load_role("draft", dev)
        tok = load_tok("target")
        prompt = chat_ids(tok, "Natalia sold clips to 48 of her friends in April, and then she sold half as many "
                               "clips in May. How many clips did Natalia sell altogether in April and May?")
        models = {"target": role_record("target"), "draft": role_record("draft"), "eos_ids": sorted(eos_ids(tok))}
    tol = 1e-4 if next(target.parameters()).dtype == torch.float32 else 2e-2
    cache = cache_suite(target, draft, prompt, tol)
    for name, run in toy["runs"].items():
        write_rows(out / f"joint_{name}.jsonl.gz", run.pop("table"))
    hf_table = hf.pop("table")
    write_rows(out / "joint_hf_tiny.jsonl.gz", hf_table)
    summary = {"toy": toy, "hf_tiny_joint": hf, "cache": cache, "models": models, "quick": args.quick,
               "seconds": time.time() - t0, "all_pass": toy["all_pass"] and hf["pass"] and cache["all_pass"],
               "provenance": provenance({"task": "task3_markov_check"})}
    write_json(out / "summary.json", summary)
    for name, run in toy["runs"].items():
        print(f"{name:42s} chi2={run['chi2']:9.2f} dof={run['dof']:2d} p={run['p_value']:.4g}")
    print(f"hf_tiny_joint chi2={hf['chi2']:.2f} dof={hf['dof']} p={hf['p_value']:.4g}")
    print("cache all_pass", cache["all_pass"], "| overall", summary["all_pass"])


if __name__ == "__main__":
    main()
