"""Exact speculative sampling (Leviathan et al., 2023) and a matched target-only sampler for HF causal LMs.

Conventions shared by both samplers
  * batch size 1, no padding (no attention mask is needed; sequences are never padded);
  * next-token law = softmax(logits / T) in FP32 over the full vocabulary (T=1, top-p=1: no truncation, no
    repetition penalty, no other logits processor);
  * every random draw comes from ONE explicit torch.Generator seeded per (prompt, repetition) by the caller;
  * cache invariant: after every step each model's DynamicCache holds the committed sequence EXCEPT its last token,
    so the next forward pass feeds `ids[cache_len:]` (the last token, or two tokens when the draft must catch up);
  * stopping: at most `max_new_tokens` new tokens; the first EOS token is emitted and ends generation, and
    nothing after it is ever emitted.

One speculative round with proposal length g = min(gamma, remaining budget):
  1. draft proposal: g sequential draft passes, d_i ~ q_i = q(. | ids, d_<i);
  2. target verification: ONE target pass over [ids[t_cache:], d_1..d_g] gives p_1..p_{g+1};
  3. acceptance (accept_reject): accept d_i while u_i * q_i(d_i) < p_i(d_i), i.e. with prob min(1, p/q); at the
     first rejection sample from the normalised residual [p - q]_+; if all g are accepted sample a bonus token from
     p_{g+1}; then truncate the emitted block at the first EOS and at the token budget (finalize_round);
  4. cache rollback/advance: crop the target cache to len(ids) - 1 (drops rejected proposals); crop the draft cache
     to at most len(ids) - 1; when every proposal was accepted the draft never saw d_g, and the corrected/bonus
     token is always new to it, so the next round's first draft pass feeds those 1-2 missing tokens.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch
from transformers import DynamicCache

from common.runtime import sync


# ---------------------------------------------------------------- shared acceptance math (also used by the toy)


def probs_from_logits(logits, temperature=1.0):
    """Temperature-adjusted next-token distribution in FP32 (temperature 1 = plain softmax)."""
    return torch.softmax(logits.float() / temperature, dim=-1)


def positive_residual(p, q):
    """Normalised [p - q]_+ over the last dim. If it has zero mass (p == q, where rejection has probability 0 but
    can still occur through floating-point rounding) fall back to p."""
    r = torch.clamp(p - q, min=0.0)
    mass = r.sum(-1, keepdim=True)
    return torch.where(mass > 0, r / mass.clamp_min(1e-30), p)


def accept_reject(p, q, draft_tokens, generator, residual_fn=positive_residual):
    """Batched exact acceptance for B independent rounds of proposal length g.

    p: [B, g+1, V] target probabilities at the g+1 verified positions; q: [B, g, V] draft probabilities;
    draft_tokens: [B, g] proposals (d_i ~ q_i). Returns (n_accepted [B] in 0..g, next_token [B], bonus [B] bool):
    next_token is drawn from residual_fn(p_n, q_n) at the first rejection n < g, or from p_g (bonus) if n == g.
    `residual_fn` exists only so the Markov negative control can inject a wrong residual.
    """
    B, g = draft_tokens.shape
    rows = torch.arange(B, device=p.device)
    p_tok = p[:, :g].gather(-1, draft_tokens[..., None]).squeeze(-1)
    q_tok = q.gather(-1, draft_tokens[..., None]).squeeze(-1)
    u = torch.rand(B, g, generator=generator, device=p.device)
    accepted = u * q_tok < p_tok                        # u < p/q  <=>  accept with probability min(1, p/q)
    n = accepted.long().cumprod(-1).sum(-1)             # length of the accepted prefix
    bonus = n == g
    p_n = p[rows, n]                                    # target law at the first non-accepted position
    q_n = q[rows, n.clamp(max=g - 1)]
    dist = torch.where(bonus[:, None], p_n, residual_fn(p_n, q_n))
    next_token = torch.multinomial(dist, 1, generator=generator).squeeze(-1)
    return n, next_token, bonus


def finalize_round(draft_tokens, n_accepted, next_token, remaining, eos):
    """Tokens a round emits: accepted drafts + corrected/bonus token, cut after the first EOS and at the budget.
    Returns (emitted list, stop_reason or None)."""
    block = list(draft_tokens[:n_accepted]) + [next_token]
    for i, t in enumerate(block):
        if t in eos:
            block = block[:i + 1]
            break
    block = block[:remaining]
    if block and block[-1] in eos:
        return block, "eos"
    if len(block) == remaining:
        return block, "length"
    return block, None


# ---------------------------------------------------------------- timing


class Phases:
    """Synchronised per-phase timers (seconds). When disabled nothing is synchronised or recorded."""

    def __init__(self, enabled=True):
        self.enabled = enabled
        self.totals = {}
        self.last = 0.0

    def __call__(self, name):
        return _Phase(self, name)


class _Phase:
    def __init__(self, owner, name):
        self.owner, self.name = owner, name

    def __enter__(self):
        if self.owner.enabled:
            sync()
            self.start = time.perf_counter()

    def __exit__(self, *exc):
        if self.owner.enabled:
            sync()
            self.owner.last = time.perf_counter() - self.start
            self.owner.totals[self.name] = self.owner.totals.get(self.name, 0.0) + self.owner.last


@dataclass
class Generation:
    tokens: list
    stop_reason: str                    # "eos" or "length"
    prompt_len: int
    target_passes: int = 0
    draft_passes: int = 0
    rounds: list = field(default_factory=list)
    timing: dict = field(default_factory=dict)
    target_logp: list = field(default_factory=list)   # debug only: log p_T of each emitted token as used


def _step(model, ids, cache):
    """One cached forward over `ids` (1-D LongTensor) -> logits [len(ids), V]."""
    return model(input_ids=ids[None], past_key_values=cache, use_cache=True).logits[0]


def _prefill(model, prompt, phases):
    cache = DynamicCache()
    with phases("prefill"):
        if len(prompt) > 1:
            _step(model, prompt[:-1], cache)
    return cache


def _finish_timing(phases, start, parts):
    sync()
    total = time.perf_counter() - start
    timing = {k: phases.totals.get(k, 0.0) for k in ("prefill",) + parts}
    timing["total"] = total
    timing["host_overhead"] = total - sum(timing[k] for k in ("prefill",) + parts)
    return timing


@torch.inference_mode()
def target_only_generate(model, prompt_ids, max_new_tokens, eos, generator, temperature=1.0, timing=True,
                         debug=False):
    """Plain autoregressive sampling with the same conventions as speculative_generate (the baseline)."""
    dev = next(model.parameters()).device
    phases = Phases(timing)
    sync()
    start = time.perf_counter()
    ids = torch.as_tensor(prompt_ids, device=dev, dtype=torch.long)
    cache = _prefill(model, ids, phases)
    out = Generation(tokens=[], stop_reason="length", prompt_len=len(prompt_ids))
    while len(out.tokens) < max_new_tokens:
        with phases("target_forward"):
            logits = _step(model, ids[cache.get_seq_length():], cache)[-1]
        out.target_passes += 1
        with phases("sampling"):
            p = probs_from_logits(logits, temperature)
            tok = torch.multinomial(p, 1, generator=generator)
            t = int(tok)
        if debug:
            out.target_logp.append(float(torch.log(p[t])))
        out.tokens.append(t)
        ids = torch.cat([ids, tok])
        if t in eos:
            out.stop_reason = "eos"
            break
    out.timing = _finish_timing(phases, start, ("target_forward", "sampling"))
    return out


@torch.inference_mode()
def speculative_generate(target, draft, prompt_ids, gamma, max_new_tokens, eos, generator, temperature=1.0,
                         timing=True, residual_fn=positive_residual, debug=False):
    """Exact speculative sampling: the returned tokens follow the target's sampling law for any draft.

    `gamma` is an int or a callable(round_index, remaining) -> int (variable proposal length).
    Per-round records: proposed, accepted, examined, bonus, emitted, truncated, target/draft passes and the four
    synchronised time parts (draft proposal, target verification, acceptance/residual sampling, cache rollback).
    """
    dev = next(target.parameters()).device
    phases = Phases(timing)
    sync()
    start = time.perf_counter()
    ids = torch.as_tensor(prompt_ids, device=dev, dtype=torch.long)
    t_cache = _prefill(target, ids, phases)
    d_cache = _prefill(draft, ids, phases)
    out = Generation(tokens=[], stop_reason="length", prompt_len=len(prompt_ids))
    while True:
        remaining = max_new_tokens - len(out.tokens)
        g = gamma(len(out.rounds), remaining) if callable(gamma) else gamma
        g = max(1, min(int(g), remaining))
        rec = {"proposed": g}

        # 1. draft proposals: g sequential passes; the first also feeds any tokens the draft cache is missing
        with phases("draft"):
            work, qs = ids, []
            for _ in range(g):
                q = probs_from_logits(_step(draft, work[d_cache.get_seq_length():], d_cache)[-1], temperature)
                work = torch.cat([work, torch.multinomial(q, 1, generator=generator)])
                qs.append(q)
            drafts, q = work[len(ids):], torch.stack(qs)
        out.draft_passes += g
        rec["draft_s"] = phases.last

        # 2. one target pass over the pending token(s) and all g proposals -> g+1 target distributions
        with phases("verify"):
            logits = _step(target, work[t_cache.get_seq_length():], t_cache)[-(g + 1):]
            p = probs_from_logits(logits, temperature)
        out.target_passes += 1
        rec["verify_s"] = phases.last

        # 3. stochastic acceptance, residual / bonus sampling, EOS and budget truncation
        with phases("accept"):
            n, nxt, bonus = accept_reject(p[None], q[None], drafts[None], generator, residual_fn)
            n, nxt = int(n), int(nxt)
            emitted, stop = finalize_round(drafts.tolist(), n, nxt, remaining, eos)
        rec["accept_s"] = phases.last
        if debug:
            out.target_logp.extend(float(torch.log(p[i, t])) for i, t in enumerate(emitted))

        # 4. advance the committed sequence; roll both caches back to len(ids) - 1 valid entries
        with phases("cache"):
            ids = torch.cat([ids, torch.as_tensor(emitted, device=dev, dtype=torch.long)])
            t_cache.crop(len(ids) - 1)
            d_cache.crop(min(d_cache.get_seq_length(), len(ids) - 1))
        rec["cache_s"] = phases.last

        rec.update(accepted=n, examined=n + 1 if n < g else g, bonus=bool(bonus), emitted=len(emitted),
                   truncated=n + 1 - len(emitted))
        out.rounds.append(rec)
        out.tokens.extend(emitted)
        if stop is not None:
            out.stop_reason = stop
            break
    out.timing = _finish_timing(phases, start, ("draft", "verify", "accept", "cache"))
    return out


def round_summary(gen: Generation):
    """Per-prompt acceptance/work statistics of one speculative generation."""
    r = gen.rounds
    acc = sum(x["accepted"] for x in r)
    exam = sum(x["examined"] for x in r)
    prop = sum(x["proposed"] for x in r)
    n = max(len(gen.tokens), 1)
    return {"rounds": len(r), "accepted": acc, "examined": exam, "proposed": prop,
            "bonus_rounds": sum(x["bonus"] for x in r), "truncated_tokens": sum(x["truncated"] for x in r),
            "accept_per_examined": acc / exam if exam else None, "accept_per_proposed": acc / prop if prop else None,
            "mean_accepted_prefix": acc / len(r) if r else None, "tokens_per_round": len(gen.tokens) / max(len(r), 1),
            "target_passes_per_token": gen.target_passes / n, "draft_passes": gen.draft_passes}
