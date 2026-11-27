"""Steps 2, 6, 7: speculative-decoding benchmark, cost model and standalone answer quality.

Primary benchmark (stages `baseline` = original draft only, `final` = original + the four merged drafts):
  * the 120 test prompts (60 GSM8K test, 30 familiar + 30 held-out short-form), temperature 1, top-p 1,
    gamma in {2, 4}, two paired repetitions, EOS-aware, at most 64 new tokens;
  * each prompt/repetition is run as an adjacent pair (target-only, speculative) with the same seed
    6304 + 1009*j + 7919*rep, the pair order alternating with (j + rep); the condition order (draft, gamma) is
    reversed on the second repetition (counterbalancing). Every condition therefore has its own adjacent target-only
    timing;
  * each (draft, gamma, rep) unit is saved separately (resumable); drafts may be split over two GPUs with
    --drafts (one process each, CUDA_VISIBLE_DEVICES); every process measures its own setup/costs file and its own
    adjacent target-only references, then `--aggregate-only` combines all units;
  * a 24-math-prompt diagnostic with a fixed 64-token output (EOS ignored, timing only) uses the same pairing;
  * isolated per-step costs (draft single step, target single step, target verification of gamma+1 tokens) at
    several context lengths give c and v_gamma; the cost model predicts S_hat = (1 + sum_j alpha^j) / (gamma c + v)
    with alpha = accepted / examined; break-even alpha solves 1 + sum_j alpha^j = gamma c + v.
Quality stage: standalone sampled answers (temperature 1, two repetitions) of the original draft, the merged drafts
and the target (reference): GSM8K with a 512-token cap and numeric answer extraction; short-form with a 32-token cap,
exact answer and format compliance. Quality uses batched HF generate() with an explicit GenerationConfig
(no repetition penalty, top_k=0, model defaults disabled), left padding and global seeding per batch; it is not timed.

python -m task3_specdec.spec_eval --stage baseline|final|quality [--limit N] [--drafts ...] [--gammas 2 4]
"""
from __future__ import annotations

import argparse
import os
import time
from collections import defaultdict

import numpy as np
import torch
from transformers import DynamicCache, GenerationConfig

from common.io import read_json, write_json
from common.runtime import SEED, device, peak_memory, provenance, reset_peak, sync, timed
from common.stats import paired_bootstrap
from task3_specdec.data import (QUALITY_MATH_CAP, QUALITY_SHORT_CAP, chat_ids, check_tokenizers, eos_ids,
                                load_merged, load_role, load_tok, math_correct, merged_dir, out_dirs, read_rows,
                                role_record, short_scores, test_prompts, write_rows)
from task3_specdec.sampler import round_summary, speculative_generate, target_only_generate

RUNS = ("offpolicy_s6304", "offpolicy_s6305", "onpolicy_s6304", "onpolicy_s6305")
GAMMAS = (2, 4)
REPS = 2
PRIMARY_CAP = 64
DIAG_PROMPTS = 24
OUT_BINS = ((1, 16), (17, 32), (33, 64))


def prompt_seed(j, rep):
    return 6304 + 1009 * j + 7919 * rep


def select(limit=None):
    prompts = list(enumerate(test_prompts()))
    if limit:
        prompts = [x for x in prompts if x[1]["domain"] == "math"][:limit // 2] + \
                  [x for x in prompts if x[1]["domain"] == "short"][:limit - limit // 2]
    return prompts


def load_draft(name, dev, smoke):
    return load_role("draft", dev) if name == "original" else load_merged(merged_dir(name, smoke), dev)


def draft_record(name, smoke):
    return role_record("draft") if name == "original" else {"merged_checkpoint": str(merged_dir(name, smoke))}


# ---------------------------------------------------------------- cost model


def predicted_speedup(alpha, gamma, c, v):
    return (1 + sum(alpha ** j for j in range(1, gamma + 1))) / (gamma * c + v)


def break_even_alpha(gamma, c, v):
    """Smallest alpha in [0, 1] with 1 + sum_{j<=gamma} alpha^j > gamma c + v (None if no such alpha exists)."""
    cost = gamma * c + v
    if cost < 1:
        return 0.0
    if cost >= gamma + 1:
        return None
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if 1 + sum(mid ** j for j in range(1, gamma + 1)) <= cost else (lo, mid)
    return hi


@torch.inference_mode()
def step_cost_ms(model, context, n_new, repeats=10, warmup=3):
    """Median synchronized time of one cached forward over n_new tokens after `context` (cache cropped back)."""
    dev = next(model.parameters()).device
    cache = DynamicCache()
    model(input_ids=torch.tensor([context[:-1]], device=dev), past_key_values=cache, use_cache=True)
    base = cache.get_seq_length()
    feed = torch.tensor([(context[-1:] + context[:n_new])[:n_new]], device=dev)

    def one():
        model(input_ids=feed, past_key_values=cache, use_cache=True)
        cache.crop(base)
    return timed(one, repeats=repeats, warmup=warmup)["median_ms"]


def measure_costs(target, drafts, contexts, gammas, repeats=10):
    """Isolated decode costs at several context lengths -> c and v_gamma per draft (median over contexts)."""
    rows = []
    for ctx in contexts:
        t1 = step_cost_ms(target, ctx, 1, repeats)
        row = {"context_tokens": len(ctx), "target_step_ms": t1,
               **{f"target_verify_g{g}_ms": step_cost_ms(target, ctx, g + 1, repeats) for g in gammas}}
        for name, model in drafts.items():
            row[f"draft_step_ms|{name}"] = step_cost_ms(model, ctx, 1, repeats)
        rows.append(row)
    out = {"per_context": rows, "unit": "ms (median of repeats, CUDA-synchronized)", "repeats": repeats}
    for g in gammas:
        out[f"v_g{g}"] = float(np.median([r[f"target_verify_g{g}_ms"] / r["target_step_ms"] for r in rows]))
    for name in drafts:
        out[f"c|{name}"] = float(np.median([r[f"draft_step_ms|{name}"] / r["target_step_ms"] for r in rows]))
    return out


def cost_contexts(tok, prompts):
    ids = sorted((chat_ids(tok, row["prompt"]) for _, row in prompts), key=len)
    long = [t for x in ids for t in x]
    picks = [ids[0], ids[len(ids) // 2], ids[-1], (long * 4)[:256], (long * 8)[:512]]
    return [p for p in picks if len(p) >= 2]


# ---------------------------------------------------------------- benchmark units


def gen_record(g, mode, meta):
    total = g.timing["total"]
    rec = {**meta, "mode": mode, "new_tokens": len(g.tokens), "stop_reason": g.stop_reason,
           "eos": g.stop_reason == "eos", "truncated": g.stop_reason == "length", "latency_s": total,
           "prefill_s": g.timing["prefill"], "decode_s": total - g.timing["prefill"],
           "tokens_per_s": len(g.tokens) / total, "decode_tokens_per_s": len(g.tokens) / max(total - g.timing["prefill"],
                                                                                              1e-9),
           "timing": g.timing, "target_passes": g.target_passes, "draft_passes": g.draft_passes,
           "prompt_tokens": g.prompt_len, "tokens": g.tokens}
    if mode == "spec":
        rec.update(round_summary(g))
        rec["round_records"] = [[r["proposed"], r["accepted"], r["emitted"], int(r["bonus"]), r["draft_s"],
                                 r["verify_s"], r["accept_s"], r["cache_s"]] for r in g.rounds]
    return rec


def run_unit(target, draft, name, gamma, rep, prompts, tok, eos, cap):
    dev = next(target.parameters()).device
    rows = []
    reset_peak()
    for j, row in prompts:
        ids = chat_ids(tok, row["prompt"])
        seed = prompt_seed(j, rep)
        spec_first = (j + rep) % 2 == 0
        meta = {"prompt_id": row["id"], "j": j, "workload": row["workload"], "rep": rep, "draft": name,
                "gamma": gamma, "seed": seed, "spec_first": spec_first, "cap": cap}
        for mode in (("spec", "target") if spec_first else ("target", "spec")):
            gen = torch.Generator(device=dev).manual_seed(seed)
            if mode == "spec":
                g = speculative_generate(target, draft, ids, gamma, cap, eos, gen)
            else:
                g = target_only_generate(target, ids, cap, eos, gen)
            rows.append(gen_record(g, mode, meta))
    return rows, peak_memory()


@torch.inference_mode()
def memory_probe(target, drafts, tok, eos, prompts, gammas, cap):
    """Activation/cache memory increment above the resident weights, per mode, on the longest prompt."""
    if not torch.cuda.is_available():
        return None
    ids = max((chat_ids(tok, r["prompt"]) for _, r in prompts), key=len)
    weights = lambda m: sum(p.numel() * p.element_size() for p in m.parameters()) / 2**20
    out = {"target_weights_mb": weights(target)}
    gen = lambda: torch.Generator(device="cuda").manual_seed(SEED)
    sync()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    target_only_generate(target, ids, cap, set(), gen(), timing=False)
    out["target_only_increment_mb"] = (torch.cuda.max_memory_allocated() - base) / 2**20
    for name, d in drafts.items():
        out[f"draft_weights_mb|{name}"] = weights(d)
        for g in gammas:
            torch.cuda.reset_peak_memory_stats()
            speculative_generate(target, d, ids, g, cap, set(), gen(), timing=False)
            out[f"spec_increment_mb|{name}|g{g}"] = (torch.cuda.max_memory_allocated() - base) / 2**20
    out["note"] = "peak allocated = resident weights of the models used + increment"
    return out


def warmup(target, drafts, tok, eos, gammas):
    """First-call (cold) vs warmed timing on a training prompt; excluded from all benchmark numbers."""
    from task3_specdec.data import load_gsm8k
    ids = chat_ids(tok, load_gsm8k("train")[0]["prompt"])
    dev = next(target.parameters()).device
    out = {}
    for i in range(2):
        g = target_only_generate(target, ids, 16, eos, torch.Generator(device=dev).manual_seed(i))
        out[f"target_only_call{i}"] = g.timing
        for name, d in drafts.items():
            for gm in gammas:
                g = speculative_generate(target, d, ids, gm, 16, eos, torch.Generator(device=dev).manual_seed(i))
                out[f"spec|{name}|g{gm}|call{i}"] = g.timing
    return out


# ---------------------------------------------------------------- aggregation


def ratio_bootstrap(t_time, t_tok, s_time, s_tok, n_resamples=2000, seed=SEED):
    """Speedup = (target time per token) / (speculative time per token), pooled; CI by resampling prompts."""
    arrs = [np.asarray(x, float) for x in (t_time, t_tok, s_time, s_tok)]
    point = (arrs[0].sum() / arrs[1].sum()) / (arrs[2].sum() / arrs[3].sum())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arrs[0]), size=(n_resamples, len(arrs[0])))
    boot = (arrs[0][idx].sum(1) / arrs[1][idx].sum(1)) / (arrs[2][idx].sum(1) / arrs[3][idx].sum(1))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"speedup": float(point), "ci95": [float(lo), float(hi)], "prompts": len(arrs[0]),
            "resamples": n_resamples}


def per_prompt(rows, field):
    """Mean of `field` over repetitions, keyed by prompt id."""
    acc = defaultdict(list)
    for r in rows:
        if r.get(field) is not None:
            acc[r["prompt_id"]].append(r[field])
    return {k: float(np.mean(v)) for k, v in acc.items()}


def pooled(rows):
    if not rows:
        return None
    tok = sum(r["new_tokens"] for r in rows)
    out = {"runs": len(rows), "output_tokens": tok, "mean_new_tokens": tok / len(rows),
           "eos_rate": float(np.mean([r["eos"] for r in rows])), "truncation_rate": float(np.mean([r["truncated"]
                                                                                                  for r in rows])),
           "mean_latency_s": float(np.mean([r["latency_s"] for r in rows])),
           "mean_tokens_per_s": float(np.mean([r["tokens_per_s"] for r in rows])),
           "pooled_tokens_per_s": tok / sum(r["latency_s"] for r in rows),
           "target_passes_per_token": sum(r["target_passes"] for r in rows) / tok,
           "mean_prefill_s": float(np.mean([r["prefill_s"] for r in rows])),
           "time_parts_s": {k: float(np.sum([r["timing"][k] for r in rows])) for k in rows[0]["timing"]}}
    if rows[0]["mode"] == "spec":
        acc, exam, prop = (sum(r[k] for r in rows) for k in ("accepted", "examined", "proposed"))
        rounds = sum(r["rounds"] for r in rows)
        out.update(accepted=acc, examined=exam, proposed=prop, rounds=rounds, accept_per_examined=acc / exam,
                   accept_per_proposed=acc / prop, mean_accepted_prefix=acc / rounds,
                   draft_passes_per_token=sum(r["draft_passes"] for r in rows) / tok,
                   bonus_rate=sum(r["bonus_rounds"] for r in rows) / rounds,
                   per_round_ms={k: 1000 * out["time_parts_s"][k] / rounds for k in ("draft", "verify", "accept",
                                                                                      "cache")},
                   draft_ms_per_pass=1000 * out["time_parts_s"]["draft"] / sum(r["draft_passes"] for r in rows))
    else:
        out["target_ms_per_step"] = 1000 * (out["time_parts_s"]["target_forward"] + out["time_parts_s"]["sampling"]) \
            / sum(r["target_passes"] for r in rows)
    return out


def condition_summary(rows, costs, name, gamma):
    spec = [r for r in rows if r["mode"] == "spec"]
    base = [r for r in rows if r["mode"] == "target"]
    sp, tg = pooled(spec), pooled(base)
    pids = sorted(per_prompt(spec, "latency_s"))
    pp = {f: (per_prompt(base, f), per_prompt(spec, f)) for f in ("latency_s", "new_tokens", "tokens_per_s")}
    speed = ratio_bootstrap([pp["latency_s"][0][p] for p in pids], [pp["new_tokens"][0][p] for p in pids],
                            [pp["latency_s"][1][p] for p in pids], [pp["new_tokens"][1][p] for p in pids])
    alpha = sp["accept_per_examined"]
    c_iso, v_iso = costs[f"c|{name}"], costs[f"v_g{gamma}"]
    c_run = sp["draft_ms_per_pass"] / tg["target_ms_per_step"]
    v_run = sp["per_round_ms"]["verify"] / tg["target_ms_per_step"]
    out = {"draft": name, "gamma": gamma, "speculative": sp, "target_only_adjacent": tg,
           "measured_speedup": speed,
           "tokens_per_s_bootstrap_spec_minus_target": paired_bootstrap([pp["tokens_per_s"][0][p] for p in pids],
                                                                         [pp["tokens_per_s"][1][p] for p in pids]),
           "cost_model": {"alpha_accept_per_examined": alpha,
                          "isolated": {"c": c_iso, "v": v_iso, "predicted_speedup": predicted_speedup(alpha, gamma,
                                                                                                    c_iso, v_iso),
                                       "break_even_alpha": break_even_alpha(gamma, c_iso, v_iso)},
                          "in_run": {"c": c_run, "v": v_run,
                                     "predicted_speedup": predicted_speedup(alpha, gamma, c_run, v_run),
                                     "break_even_alpha": break_even_alpha(gamma, c_run, v_run)},
                          "note": "break_even_alpha None = no alpha in [0,1] reaches the cost; 0.0 = always faster"},
           "by_workload": {}, "by_output_length": {}}
    for w in ("math", "familiar", "heldout"):
        s, b = [r for r in spec if r["workload"] == w], [r for r in base if r["workload"] == w]
        if s:
            out["by_workload"][w] = {"speculative": pooled(s), "target_only": pooled(b),
                                     "speedup": ratio_bootstrap(*_pairs(b, s))}
    for lo, hi in OUT_BINS:
        s = [r for r in spec if lo <= r["new_tokens"] <= hi]
        if s:
            out["by_output_length"][f"[{lo},{hi}]"] = pooled(s)
    return out


def _pairs(base, spec):
    pids = sorted(per_prompt(spec, "latency_s"))
    b_l, b_n, s_l, s_n = (per_prompt(base, "latency_s"), per_prompt(base, "new_tokens"),
                          per_prompt(spec, "latency_s"), per_prompt(spec, "new_tokens"))
    return [b_l[p] for p in pids], [b_n[p] for p in pids], [s_l[p] for p in pids], [s_n[p] for p in pids]


def compare_to_original(units, names, gammas):
    """Prompt-paired bootstrap: trained draft minus original draft (same gamma, same seeds)."""
    out = {}
    for g in gammas:
        orig = [r for r in units.get(("original", g), []) if r["mode"] == "spec"]
        if not orig:
            continue
        for name in names:
            if name == "original" or (name, g) not in units:
                continue
            spec = [r for r in units[(name, g)] if r["mode"] == "spec"]
            for field in ("accept_per_examined", "tokens_per_s", "latency_s", "target_passes_per_token"):
                if field == "target_passes_per_token":
                    for r in orig + spec:
                        r[field] = r["target_passes"] / max(r["new_tokens"], 1)
                a, b = per_prompt(orig, field), per_prompt(spec, field)
                pids = sorted(set(a) & set(b))
                out[f"{name}|g{g}|{field}"] = paired_bootstrap([a[p] for p in pids], [b[p] for p in pids])
    return out


def amortization(units, names, gammas, smoke):
    """Training-cost break-even in requests, from measured per-request latency savings."""
    res_dir = out_dirs(smoke)[0]
    merge_file = res_dir / "merge" / "summary.json"
    merge = read_json(merge_file) if merge_file.exists() else {}
    out = {}
    for name in names:
        if name == "original":
            continue
        dfile = res_dir / "distill" / name / "summary.json"
        if not dfile.exists():
            continue
        sec = read_json(dfile)["seconds"]
        merge_s = merge.get("adapters", {}).get(name, {}).get("merge_seconds", 0.0)
        own = sec["teacher_scoring"] + sec["student_rollout"] + sec["backward_update"] + merge_s
        costs = {"full_pool_per_run": own + sec["teacher_generation_pool"],
                 "pool_shared_by_two_seeds": own + sec["teacher_generation_pool"] / 2}
        for g in gammas:
            if (name, g) not in units:
                continue
            spec = [r for r in units[(name, g)] if r["mode"] == "spec"]
            base = [r for r in units[(name, g)] if r["mode"] == "target"]
            orig = [r for r in units.get(("original", g), []) if r["mode"] == "spec"]
            savings = {"vs_target_only": np.mean(list(per_prompt(base, "latency_s").values())) -
                       np.mean(list(per_prompt(spec, "latency_s").values()))}
            if orig:
                savings["vs_original_draft"] = np.mean(list(per_prompt(orig, "latency_s").values())) - \
                    np.mean(list(per_prompt(spec, "latency_s").values()))
            out[f"{name}|g{g}"] = {
                "training_seconds": costs, "mean_saving_s_per_request": savings,
                "break_even_requests": {f"{c}|{s}": (costs[c] / v if v > 0 else None)
                                        for c in costs for s, v in savings.items()},
                "note": "None = no saving per request, the training cost is never recovered; requests = 64-token "
                        "EOS-aware benchmark requests"}
    return out


# ---------------------------------------------------------------- stages


def bench_stage(stage, names, gammas, reps, limit):
    smoke = bool(limit)
    res = out_dirs(smoke)[0] / f"spec_{stage}"
    dev = device()
    tok = load_tok("target")
    tokcheck = check_tokenizers(tok, load_tok("draft"))
    eos = eos_ids(tok)
    names = [n for n in names if n == "original" or (merged_dir(n, smoke) / "config.json").exists()]
    if not names:
        raise SystemExit("no drafts available")
    prompts = select(limit)
    diag = [x for x in prompts if x[1]["domain"] == "math"][:DIAG_PROMPTS]
    target = load_role("target", dev)
    drafts = {n: load_draft(n, dev, smoke) for n in names}
    setup_file = res / f"setup_{'+'.join(names)}.json"     # one per process, so drafts can be split over GPUs
    if not setup_file.exists():
        write_json(setup_file, {"drafts": names, "gammas": list(gammas),
                                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "warmup": warmup(target, drafts, tok, eos, gammas),
            "costs": measure_costs(target, drafts, cost_contexts(tok, prompts), gammas, 3 if smoke else 10),
            "memory": memory_probe(target, drafts, tok, eos, prompts, gammas, PRIMARY_CAP),
            "tokenizer_check": tokcheck, "provenance": provenance({"task": f"task3_spec_{stage}"})})
    conditions = [(n, g) for n in names for g in gammas]
    for kind, subset, cap, eos_set in (("primary", prompts, PRIMARY_CAP, eos), ("diag", diag, PRIMARY_CAP, set())):
        for rep in range(reps):
            for name, g in (conditions if rep % 2 == 0 else conditions[::-1]):
                f = res / "units" / f"{kind}_{name}_g{g}_r{rep}.jsonl.gz"
                if f.exists():
                    continue
                t0 = time.time()
                rows, mem = run_unit(target, drafts[name], name, g, rep, subset, tok, eos_set, cap)
                for r in rows:
                    r["peak_memory_unit"] = mem
                    r["setup_file"] = setup_file.name
                write_rows(f, rows)
                print(f"{kind} {name} g{g} rep{rep}: {time.time() - t0:.1f}s", flush=True)
    aggregate(stage, names, gammas, reps, smoke)


def aggregate(stage, names, gammas, reps, smoke):
    res = out_dirs(smoke)[0] / f"spec_{stage}"
    setups = {f.stem: read_json(f) for f in sorted(res.glob("setup_*.json"))}
    costs_for = {n: s["costs"] for s in setups.values() for n in s["drafts"]}
    summary = {"stage": stage, "drafts": {n: draft_record(n, smoke) for n in names}, "gammas": list(gammas),
               "reps": reps, "cap": PRIMARY_CAP, "conditions": {}, "diagnostic_fixed64": {},
               "setups": setups,
               "protocol": "adjacent target-only/speculative pairs per prompt and repetition, same seed, pair order "
                           "alternating, condition order reversed on repetition 2",
               "provenance": provenance({"task": f"task3_spec_{stage}"})}
    units = {}
    for kind in ("primary", "diag"):
        for name in names:
            for g in gammas:
                rows = []
                for rep in range(reps):
                    f = res / "units" / f"{kind}_{name}_g{g}_r{rep}.jsonl.gz"
                    if f.exists():
                        rows += read_rows(f)
                if not rows:
                    continue
                if kind == "primary":
                    units[(name, g)] = rows
                    summary["conditions"][f"{name}|g{g}"] = condition_summary(rows, costs_for[name], name, g)
                else:
                    summary["diagnostic_fixed64"][f"{name}|g{g}"] = {
                        "speculative": pooled([r for r in rows if r["mode"] == "spec"]),
                        "target_only": pooled([r for r in rows if r["mode"] == "target"]),
                        "speedup": ratio_bootstrap(*_pairs([r for r in rows if r["mode"] == "target"],
                                                           [r for r in rows if r["mode"] == "spec"])),
                        "note": "EOS ignored for timing only (fixed 64 output tokens)"}
    summary["trained_vs_original"] = compare_to_original(units, names, gammas)
    if stage == "final":
        summary["amortization"] = amortization(units, names, gammas, smoke)
    align = out_dirs(smoke)[0] / "align" / "summary.json"
    if align.exists():
        bank = read_json(align)["tables"]["bank"]
        summary["expected_acceptance_from_banks"] = {
            b: {n: blk[n]["accept"] for n in names if blk.get(n)} for b, blk in bank.items()}
    write_json(res / "summary.json", summary)
    for key, c in summary["conditions"].items():
        print(f"{key:24s} alpha={c['speculative']['accept_per_examined']:.3f} "
              f"speedup={c['measured_speedup']['speedup']:.3f} {c['measured_speedup']['ci95']} "
              f"pred(iso)={c['cost_model']['isolated']['predicted_speedup']:.3f}")


@torch.inference_mode()
def batched_sample(model, tok, prompts, cap, eos, seed, batch_size):
    """Batched temperature-1 sampling with HF generate (quality only): explicit config, no model defaults."""
    dev = next(model.parameters()).device
    cfg = GenerationConfig(do_sample=True, temperature=1.0, top_p=1.0, top_k=0, repetition_penalty=1.0,
                           max_new_tokens=cap, eos_token_id=sorted(eos), pad_token_id=tok.pad_token_id or
                           min(eos), bos_token_id=None)
    model.generation_config = cfg
    tok.padding_side = "left"
    out = []
    for b in range(0, len(prompts), batch_size):
        batch = prompts[b:b + batch_size]
        enc = [chat_ids(tok, row["prompt"]) for _, row in batch]
        width = max(map(len, enc))
        ids = torch.full((len(enc), width), cfg.pad_token_id, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for i, e in enumerate(enc):
            ids[i, width - len(e):] = torch.tensor(e)
            mask[i, width - len(e):] = 1
        torch.manual_seed(seed + b)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed + b)
        gen = model.generate(input_ids=ids.to(dev), attention_mask=mask.to(dev), generation_config=cfg,
                             use_model_defaults=False)[:, width:].tolist()
        for (j, row), seq in zip(batch, gen):
            cut = next((i + 1 for i, t in enumerate(seq) if t in eos), None)
            seq = seq[:cut] if cut else seq
            out.append((j, row, seq, cut is not None))
    return out


def quality_stage(names, reps, limit, batch_size):
    smoke = bool(limit)
    res = out_dirs(smoke)[0] / "quality"
    dev = device()
    tok = load_tok("target")
    eos = eos_ids(tok)
    prompts = select(limit)
    math = [x for x in prompts if x[1]["domain"] == "math"]
    short = [x for x in prompts if x[1]["domain"] == "short"]
    summary = {"models": {}, "settings": {"math_cap": QUALITY_MATH_CAP, "short_cap": QUALITY_SHORT_CAP,
                                          "temperature": 1.0, "top_p": 1.0, "reps": reps, "batch_size": batch_size,
                                          "sampler": "HF generate, explicit GenerationConfig, left padding"}}
    per_model = {}
    for name in names:
        f = res / f"{name}.jsonl.gz"
        if not f.exists():
            if name not in ("target", "original") and not (merged_dir(name, smoke) / "config.json").exists():
                print("missing", name)
                continue
            model = load_role("target", dev) if name == "target" else load_draft(name, dev, smoke)
            rows = []
            for rep in range(reps):
                for subset, cap in ((math, QUALITY_MATH_CAP), (short, QUALITY_SHORT_CAP)):
                    t0 = time.time()
                    for j, row, seq, ended in batched_sample(model, tok, subset, cap, eos, SEED + 7919 * rep,
                                                             batch_size):
                        text = tok.decode(seq, skip_special_tokens=True)
                        score = math_correct(text, row["answer"]) if row["domain"] == "math" else \
                            short_scores(text, row)
                        rows.append({"model": name, "prompt_id": row["id"], "j": j, "workload": row["workload"],
                                     "rep": rep, "cap": cap, "new_tokens": len(seq), "eos": ended,
                                     "truncated": not ended, "text": text, "gold": row["answer"], **score})
                    print(name, "rep", rep, "cap", cap, f"{time.time() - t0:.1f}s", flush=True)
            write_rows(f, rows)
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        rows = read_rows(f)
        per_model[name] = rows
        block = {}
        for w in ("math", "familiar", "heldout"):
            sel = [r for r in rows if r["workload"] == w]
            if not sel:
                continue
            block[w] = {"n": len(sel), "accuracy": float(np.mean([r["correct"] for r in sel])),
                        "truncation_rate": float(np.mean([r["truncated"] for r in sel])),
                        "mean_new_tokens": float(np.mean([r["new_tokens"] for r in sel]))}
            if w == "math":
                block[w]["extractable_rate"] = float(np.mean([r["extractable"] for r in sel]))
            else:
                block[w]["format_compliance"] = float(np.mean([r["format_compliant"] for r in sel]))
                block[w]["contains_answer"] = float(np.mean([r["contains_answer"] for r in sel]))
        summary["models"][name] = {"checkpoint": draft_record(name, smoke) if name != "target" else
                                   role_record("target"), **block}
    if "original" in per_model:
        summary["vs_original_bootstrap"] = {}
        for name, rows in per_model.items():
            if name in ("original", "target"):
                continue
            for w in ("math", "familiar", "heldout"):
                a = per_prompt([r for r in per_model["original"] if r["workload"] == w], "correct")
                b = per_prompt([r for r in rows if r["workload"] == w], "correct")
                pids = sorted(set(a) & set(b))
                if pids:
                    summary["vs_original_bootstrap"][f"{name}|{w}"] = paired_bootstrap([a[p] for p in pids],
                                                                                      [b[p] for p in pids])
    summary["provenance"] = provenance({"task": "task3_quality"})
    write_json(res / "summary.json", summary)
    for name, block in summary["models"].items():
        print(name, {w: round(v["accuracy"], 3) for w, v in block.items() if isinstance(v, dict) and "accuracy" in v})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["baseline", "final", "quality"])
    ap.add_argument("--drafts", nargs="*", help="default: baseline=original; final=original + 4 merged; "
                                                "quality=target + original + 4 merged")
    ap.add_argument("--gammas", nargs="*", type=int, default=list(GAMMAS))
    ap.add_argument("--reps", type=int, default=REPS)
    ap.add_argument("--limit", type=int, help="smoke: number of prompts (writes to *_smoke dirs)")
    ap.add_argument("--batch-size", type=int, default=16, help="quality-stage generation batch")
    ap.add_argument("--aggregate-only", action="store_true")
    args = ap.parse_args()
    if args.stage == "quality":
        quality_stage(args.drafts or ["target", "original", *RUNS], args.reps, args.limit, args.batch_size)
        return
    names = args.drafts or (["original"] if args.stage == "baseline" else ["original", *RUNS])
    if args.aggregate_only:
        aggregate(args.stage, names, args.gammas, args.reps, bool(args.limit))
    else:
        bench_stage(args.stage, names, args.gammas, args.reps, args.limit)


if __name__ == "__main__":
    main()
