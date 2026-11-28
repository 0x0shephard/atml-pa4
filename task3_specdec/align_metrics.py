"""Step 5: target/draft distribution alignment on common frozen prefixes.

For every saved prefix h (bank, prompt, position) and every draft q (original, offpolicy_s6304/s6305,
onpolicy_s6304/s6305) we compute, in FP32 over the full common vocabulary, with p = p_T(.|h) at temperature 1:
forward KL(p||q), reverse KL(q||p), TV(p,q), greedy agreement argmax p == argmax q, and expected one-token
acceptance 1 - TV. Averages are token-weighted (every saved prefix counts once); all drafts are evaluated on the SAME
prefix IDs. Breakdowns: bank x workload (math / familiar extraction / held-out extraction) x position bin
([1,16], [17,32], [33,64], [65,192]). Prompt-level paired bootstrap intervals compare each trained draft with the
original draft; seed dispersion is reported per method.

Distributional consistency check: banks that sample the same target law (target_own vs exact_spec_original_gamma4;
and the teacher bank, generated with repetition_penalty forced to 1.0, see banks.py) are compared prompt-by-prompt on
target entropy, original-draft TV and response length; a 95% CI that excludes 0 flags a systematic gap.
The original_draft bank is a positive control that SHOULD differ.

All prefixes of one (bank, prompt) come from one response, so one forward pass over the longest prefix yields the
next-token logits for every saved position: the logits for position p sit at index P + p - 2 (P = prompt length).
"""
from __future__ import annotations

import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from common.io import DATA, write_json
from common.runtime import SEED, device, provenance
from task3_specdec.banks import RUNS, select_prompts
from task3_specdec.data import (chat_ids, load_merged, load_role, load_tok, merged_dir, out_dirs, read_rows,
                                test_prompts, write_rows)

PROVIDED = DATA / "prefix_banks" / "prefix_banks_locked.jsonl.gz"
POS_BINS = ((1, 16), (17, 32), (33, 64), (65, 192))
METRICS = ("fkl", "rkl", "tv", "accept", "greedy_agree")
CONSISTENCY_PAIRS = (("target_own", "exact_spec_original_gamma4"), ("teacher", "exact_spec_original_gamma4"),
                     ("teacher", "target_own"), ("teacher", "original_draft"))


def pos_bin(p):
    return next(f"[{lo},{hi}]" for lo, hi in POS_BINS if lo <= p <= hi)


def divergences(p_logits, q_logits):
    """Row-wise forward KL, reverse KL, TV and greedy agreement between softmax(p_logits) and softmax(q_logits)."""
    lp, lq = F.log_softmax(p_logits.float(), -1), F.log_softmax(q_logits.float(), -1)
    p, q = lp.exp(), lq.exp()
    return {"fkl": (p * (lp - lq)).sum(-1), "rkl": (q * (lq - lp)).sum(-1), "tv": 0.5 * (p - q).abs().sum(-1),
            "greedy_agree": (p.argmax(-1) == q.argmax(-1)).float()}


def load_banks(smoke, limit):
    keep = {row["id"] for _, row in select_prompts(limit)}
    workload = {r["id"]: r["workload"] for r in test_prompts()}
    rows = read_rows(PROVIDED) if PROVIDED.exists() else []
    for f in sorted((out_dirs(smoke)[0] / "banks").glob("*/bank.jsonl.gz")):
        rows += read_rows(f)
    rows = [r for r in rows if r["prompt_id"] in keep]
    groups = defaultdict(list)
    for r in rows:
        r["workload"] = workload[r["prompt_id"]]
        groups[(r["bank"], r["prompt_id"])].append(r)
    for g in groups.values():
        g.sort(key=lambda r: r["position"])
        longest = g[-1]["response_prefix_token_ids"]
        assert all(r["response_prefix_token_ids"] == longest[:r["position"] - 1] for r in g), "prefixes not nested"
    return groups


@torch.no_grad()
def position_logits(model, prompt_ids, group):
    """Next-token logits [n_positions, V] at every saved position of one (bank, prompt) group."""
    longest = group[-1]["response_prefix_token_ids"]
    dev = next(model.parameters()).device
    logits = model(input_ids=torch.tensor([prompt_ids + longest], device=dev),
                   logits_to_keep=len(longest) + 1).logits[0]
    return logits[torch.tensor([r["position"] - 1 for r in group], device=dev)].float()


def topk(logits, tok, k=3):
    p = torch.softmax(logits, -1)
    v, i = p.topk(k)
    return [(tok.decode([int(t)]), round(float(x), 4)) for t, x in zip(i, v)]


def weighted_bootstrap(sums_a, sums_b, counts, n_resamples=2000, seed=SEED):
    """CI for token-weighted mean(b) - mean(a), resampling prompts (clusters of prefixes)."""
    sums_a, sums_b, counts = map(np.asarray, (sums_a, sums_b, counts))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(counts), size=(n_resamples, len(counts)))
    diffs = sums_b[idx].sum(1) / counts[idx].sum(1) - sums_a[idx].sum(1) / counts[idx].sum(1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"diff": float(sums_b.sum() / counts.sum() - sums_a.sum() / counts.sum()), "ci95": [float(lo), float(hi)],
            "prompts": int(len(counts)), "resamples": n_resamples}


def paired_prompt_bootstrap(a, b, n_resamples=2000, seed=SEED):
    """Mean over prompts of (b - a) for prompt-paired statistics from two banks."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_resamples, len(a)))
    d = (b - a)[idx].mean(1)
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"diff": float((b - a).mean()), "ci95": [float(lo), float(hi)], "prompts": int(len(a)),
            "covers_zero": bool(lo <= 0 <= hi)}


def summarise(rows, drafts):
    def mean_block(sel):
        out = {"n": len(sel)}
        for d in drafts:
            out[d] = {m: float(np.mean([r["metrics"][d][m] for r in sel])) for m in METRICS} if sel else None
        return out

    keys = {"bank": lambda r: r["bank"], "bank_workload": lambda r: (r["bank"], r["workload"]),
            "bank_bin": lambda r: (r["bank"], r["bin"]), "bank_workload_bin": lambda r: (r["bank"], r["workload"],
                                                                                         r["bin"])}
    out = {}
    for name, key in keys.items():
        buckets = defaultdict(list)
        for r in rows:
            buckets[key(r)].append(r)
        out[name] = {"|".join(k) if isinstance(k, tuple) else k: mean_block(v) for k, v in sorted(buckets.items())}
    return out


def seed_dispersion(by_bank):
    out = {}
    for bank, block in by_bank.items():
        for method in ("offpolicy", "onpolicy"):
            a, b = block.get(f"{method}_s6304"), block.get(f"{method}_s6305")
            if a and b:
                out[f"{bank}|{method}"] = {m: {"s6304": a[m], "s6305": b[m], "mean": (a[m] + b[m]) / 2,
                                               "half_range": abs(a[m] - b[m]) / 2} for m in METRICS}
    return out


def trained_vs_original(rows, drafts):
    out = {}
    banks = sorted({r["bank"] for r in rows})
    for bank in banks:
        per_prompt = defaultdict(list)
        for r in rows:
            if r["bank"] == bank:
                per_prompt[r["prompt_id"]].append(r)
        pids = sorted(per_prompt)
        counts = [len(per_prompt[p]) for p in pids]
        for d in drafts:
            if d == "original":
                continue
            for m in ("accept", "fkl"):
                sa = [sum(r["metrics"]["original"][m] for r in per_prompt[p]) for p in pids]
                sb = [sum(r["metrics"][d][m] for r in per_prompt[p]) for p in pids]
                out[f"{bank}|{d}|{m}"] = weighted_bootstrap(sa, sb, counts)
    return out


def consistency(rows, lengths):
    """Prompt-paired comparison of banks that should (or, for original_draft, should not) share a prefix law."""
    stats = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["position"] <= 64:
            stats[(r["bank"], r["prompt_id"])]["target_entropy"].append(r["target_entropy"])
            stats[(r["bank"], r["prompt_id"])]["original_tv"].append(r["metrics"]["original"]["tv"])
    out = {}
    for a, b in CONSISTENCY_PAIRS:
        pids = sorted({p for (bank, p) in stats if bank == a} & {p for (bank, p) in stats if bank == b})
        if not pids:
            continue
        res = {}
        for s in ("target_entropy", "original_tv"):
            res[s] = paired_prompt_bootstrap([np.mean(stats[(a, p)][s]) for p in pids],
                                             [np.mean(stats[(b, p)][s]) for p in pids])
        la, lb = [lengths[(a, p)] for p in pids], [lengths[(b, p)] for p in pids]
        res["response_length"] = paired_prompt_bootstrap(la, lb)
        res["eos_before_192_rate"] = {a: float(np.mean([x < 192 for x in la])), b: float(np.mean([x < 192 for x in lb]))}
        out[f"{a}_vs_{b}"] = res
    return out


def run_metrics(limit=None):
    smoke = bool(limit)
    res = out_dirs(smoke)[0] / "align"
    if (res / "summary.json").exists():
        print("skip align metrics (done; delete results/.../align to recompute)")
        return
    t0 = time.time()
    groups = load_banks(smoke, limit)
    if not groups:
        raise SystemExit("no prefix banks found (provided file or results/.../banks/*/bank.jsonl.gz)")
    dev = device()
    tok = load_tok("target")
    target = load_role("target", dev)
    drafts = {"original": load_role("draft", dev)}
    for run in RUNS:
        if (merged_dir(run, smoke) / "config.json").exists():
            drafts[run] = load_merged(merged_dir(run, smoke), dev)
        else:
            print("missing merged draft", run)
    prompt_text = {r["id"]: r["prompt"] for r in test_prompts()}
    rows, lengths = [], {}
    for n, ((bank, pid), group) in enumerate(sorted(groups.items())):
        prompt_ids = chat_ids(tok, prompt_text[pid])
        p_logits = position_logits(target, prompt_ids, group)
        lp = F.log_softmax(p_logits, -1)
        entropy = -(lp.exp() * lp).sum(-1)
        per_draft = {}
        for name, model in drafts.items():
            q_logits = position_logits(model, prompt_ids, group)
            per_draft[name] = (divergences(p_logits, q_logits), q_logits)
        lengths[(bank, pid)] = group[0]["source_length"]
        for i, r in enumerate(group):
            metrics = {}
            for name, (div, _) in per_draft.items():
                metrics[name] = {m: float(div[m][i]) for m in ("fkl", "rkl", "tv", "greedy_agree")}
                metrics[name]["accept"] = 1.0 - metrics[name]["tv"]
            rows.append({"bank": bank, "prompt_id": pid, "workload": r["workload"], "position": r["position"],
                         "bin": pos_bin(r["position"]), "source_length": r["source_length"],
                         "target_entropy": float(entropy[i]), "metrics": metrics,
                         "top3": {"target": topk(p_logits[i], tok),
                                  **{name: topk(q[i], tok) for name, (_, q) in per_draft.items()}},
                         "prefix_tail": tok.decode(r["response_prefix_token_ids"][-12:])})
        if (n + 1) % 100 == 0:
            print("align", n + 1, "/", len(groups), flush=True)
    names = list(drafts)
    tables = summarise(rows, names)
    ref_bank = "teacher" if any(r["bank"] == "teacher" for r in rows) else "target_own"
    candidates = [r for r in rows if r["bank"] == ref_bank]
    spread = lambda r: max(m["tv"] for m in r["metrics"].values()) - min(m["tv"] for m in r["metrics"].values())
    disagreements = sorted(candidates, key=spread, reverse=True)[:20]
    write_rows(res / "per_example.jsonl.gz", [{k: v for k, v in r.items() if k != "top3"} for r in rows])
    write_rows(res / "disagreements.jsonl", [{**r, "tv_spread": spread(r)} for r in disagreements])
    summary = {"drafts": names, "banks": sorted({r["bank"] for r in rows}), "prefixes": len(rows),
               "tables": tables, "seed_dispersion": seed_dispersion(tables["bank"]),
               "trained_vs_original_bootstrap": trained_vs_original(rows, names),
               "consistency": consistency(rows, lengths),
               "disagreement_selection": f"top 20 prefixes of the {ref_bank} bank by spread of TV across drafts",
               "definitions": {"accept": "1 - TV (expected one-token acceptance at a fixed prefix)",
                               "weighting": "token-weighted: every saved prefix counts once",
                               "temperature": 1.0, "vocabulary": "full common vocabulary (151,936 logits)"},
               "draft_checkpoints": {k: str(merged_dir(k, smoke)) for k in names if k != "original"},
               "seconds": time.time() - t0, "provenance": provenance({"task": "task3_align"})}
    write_json(res / "summary.json", summary)
    for bank, block in tables["bank"].items():
        print(bank, {d: round(block[d]["accept"], 4) for d in names})
