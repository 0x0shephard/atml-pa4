"""Task 3 report tables and figures from saved results (no GPU, no model loading).

python -m scripts.collect_task3                                              # results/task3 -> report/task3
python -m scripts.collect_task3 --root results_smoke/task3 --out report_smoke/task3

Reads only files written by task3_specdec/{markov_check,distill,merge,banks,align_metrics,spec_eval}.py:
  markov_check/summary.json (+ joint_*.jsonl.gz)        sampler correctness
  distill/<run>/{summary.json, curve.jsonl.gz}, distill/teacher_pool/summary.json
  merge/summary.json (+ summary_job_b.json, a second independent merge job)
  align/{summary.json, per_example.jsonl.gz, disagreements.jsonl}, banks/<bank>/summary.json
  spec_baseline/summary.json, spec_final/{summary.json, setup_*.json, units/*.jsonl.gz}
  quality/{summary.json, <model>.jsonl.gz}
Sections are written with the prefixes s_ (sampler), d_ (distillation), a_ (alignment), sp_ (speculative decoding)
and t_ (task / systems). Every output (PNG at dpi 160, CSV with full precision, Markdown rounded for the report) is
listed in <out>/README.md with the result fields it came from. Missing inputs are skipped with a printed note; the
exit status is 1 if any section raised (the traceback is printed and the remaining sections still run).
"""
from __future__ import annotations

import argparse
import sys
import traceback
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common.io import ROOT, read_json, read_jsonl  # noqa: E402
from common.stats import paired_bootstrap  # noqa: E402

DPI = 160
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 6.5,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.grid": True, "grid.alpha": 0.3,
                     "figure.constrained_layout.use": True})

# ---- naming (task3_specdec/spec_eval.py RUNS/GAMMAS, banks.py, align_metrics.py)
DRAFTS = ("original", "offpolicy_s6304", "offpolicy_s6305", "onpolicy_s6304", "onpolicy_s6305")
TRAINED = DRAFTS[1:]
METHODS = ("offpolicy", "onpolicy")
SEEDS = (6304, 6305)
GAMMAS = (2, 4)
WORKLOADS = ("math", "familiar", "heldout")
WL_LABEL = {"math": "GSM8K math", "familiar": "familiar extraction", "heldout": "held-out extraction"}
SHARED_BANKS = ("teacher", "original_draft", "exact_spec_original_gamma4", "target_own")
STUDENT_BANKS = tuple(f"student_{r}" for r in TRAINED)
BANK_LABEL = {"teacher": "teacher (provided)", "original_draft": "original draft (provided)",
              "exact_spec_original_gamma4": "exact spec, original, γ=4", "target_own": "target-only (own)",
              **{f"student_{r}": f"student {r}" for r in TRAINED}}
BANK_SHORT = {"teacher": "teacher", "original_draft": "orig. draft", "exact_spec_original_gamma4": "exact spec γ=4",
              "target_own": "target own"}
POS_BINS = ("[1,16]", "[17,32]", "[33,64]", "[65,192]")
OUT_BINS = ((1, 16), (17, 32), (33, 64))
ALIGN_METRICS = ("fkl", "rkl", "tv", "greedy_agree", "accept")
METRIC_LABEL = {"fkl": "forward KL(p‖q) [nats]", "rkl": "reverse KL(q‖p) [nats]", "tv": "TV(p,q)",
                "greedy_agree": "greedy agreement", "accept": "expected acceptance 1−TV"}
COLOR = {"original": "0.35", "offpolicy_s6304": "#1f77b4", "offpolicy_s6305": "#6baed6",
         "onpolicy_s6304": "#d95f02", "onpolicy_s6305": "#fdae6b"}
WL_COLOR = {"math": "#1b9e77", "familiar": "#7570b3", "heldout": "#e7298a"}
GAMMA_MARKER = {2: "o", 4: "s"}
TIME_PARTS = ("draft", "verify", "accept", "cache")
TIME_LABEL = {"draft": "draft proposal passes", "verify": "target verification",
              "accept": "acceptance / residual sampling", "cache": "cache rollback / advance"}


# ----------------------------------------------------------------------------------------------- helpers


def num(x):
    """Result value -> float (None and non-numeric strings become NaN)."""
    if x is None:
        return np.nan
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def get(d, *keys):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def excludes_zero(block, ref=0.0):
    lo, hi = block["ci95"]
    return bool(lo > ref or hi < ref)


def method_of(draft):
    return draft.split("_")[0]


def seed_of(draft):
    return int(draft.split("_s")[-1])


def break_even_label(x):
    return "none (γc+v ≥ γ+1)" if x is None else f"{x:.3f}"


def per_prompt(rows, field):
    """Mean of `field` over repetitions, keyed by prompt id (as spec_eval.per_prompt)."""
    acc = defaultdict(list)
    for r in rows:
        if r.get(field) is not None:
            acc[r["prompt_id"]].append(r[field])
    return {k: float(np.mean(v)) for k, v in acc.items()}


def pooled(rows):
    """Pooled run statistics (same definitions as spec_eval.pooled), used for bins not stored in the summary."""
    if not rows:
        return {}
    tok = sum(r["new_tokens"] for r in rows)
    out = {"runs": len(rows), "mean_new_tokens": tok / len(rows),
           "eos_rate": float(np.mean([r["eos"] for r in rows])),
           "truncation_rate": float(np.mean([r["truncated"] for r in rows])),
           "pooled_tokens_per_s": tok / sum(r["latency_s"] for r in rows),
           "mean_latency_s": float(np.mean([r["latency_s"] for r in rows])),
           "target_passes_per_token": sum(r["target_passes"] for r in rows) / tok}
    if rows[0]["mode"] == "spec":
        acc, exam, rounds = (sum(r[k] for r in rows) for k in ("accepted", "examined", "rounds"))
        out.update(accept_per_examined=acc / exam if exam else np.nan,
                   mean_accepted_prefix=acc / rounds if rounds else np.nan)
    return out


def cluster_bootstrap(sums_a, sums_b, counts, n_resamples, seed=6304):
    """Token-weighted mean(b) - mean(a) with prompts as resampling clusters (as align_metrics.weighted_bootstrap)."""
    sums_a, sums_b, counts = (np.asarray(x, float) for x in (sums_a, sums_b, counts))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(counts), size=(n_resamples, len(counts)))
    diffs = sums_b[idx].sum(1) / counts[idx].sum(1) - sums_a[idx].sum(1) / counts[idx].sum(1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"diff": float(sums_b.sum() / counts.sum() - sums_a.sum() / counts.sum()), "ci95": [float(lo), float(hi)],
            "prompts": int(len(counts)), "resamples": n_resamples}


def legend_drafts(ax, drafts=DRAFTS, **kw):
    handles = [plt.Line2D([], [], color=COLOR[d], marker="o", ls="", label=d) for d in drafts]
    ax.legend(handles=handles, **kw)


class Report:
    """Writes outputs into one directory and remembers what each file is and where its numbers came from."""

    def __init__(self, out):
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.entries, self.notes, self.failed = [], [], []

    def note(self, part, msg):
        print(f"[{part}] note: {msg}")
        self.notes.append(f"{part}: {msg}")

    def _register(self, rel, what, sources):
        self.entries.append((rel, what, sources))
        print("wrote", self.out / rel)

    def table(self, df, name, what, sources, md=None, preface=""):
        """df -> <name>.csv (full precision); md (default df) -> <name>.md."""
        df.to_csv(self.out / f"{name}.csv", index=False)
        md = df if md is None else md
        body = md.to_markdown(index=False, floatfmt=".4g") if len(md) else "_no rows_"
        text = f"# {what}\n\n{preface.strip()}\n\n{body}\n" if preface else f"# {what}\n\n{body}\n"
        (self.out / f"{name}.md").write_text(text)
        self._register(f"{name}.csv / {name}.md", what, sources)

    def figure(self, fig, rel, what, sources):
        fig.savefig(self.out / rel, dpi=DPI)
        plt.close(fig)
        self._register(rel, what, sources)

    def text(self, rel, content, what, sources):
        (self.out / rel).write_text(content)
        self._register(rel, what, sources)

    def section(self, name, fn, *args):
        try:
            fn(*args)
        except Exception:  # keep going so one broken input does not hide the other parts
            traceback.print_exc()
            self.note(name, "FAILED with an exception (traceback above); outputs of this section may be missing")
            self.failed.append(name)

    def readme(self, root, out):
        lines = ["# Task 3 report tables and figures", "",
                 f"Generated by `python -m scripts.collect_task3 --root {root} --out {out}` from saved result files "
                 "only (no model is loaded and no experiment is re-run). CSVs keep full precision; Markdown tables "
                 "are rounded for the report. Bootstrap intervals are 95% percentile intervals over prompts "
                 "(2,000 resamples unless stated); speculative-decoding differences between drafts use "
                 "`common.stats.paired_bootstrap` on per-prompt means over the two repetitions. Training seeds are "
                 "always listed separately; a 'seed mean' is the average of the two seeds and 'half-range' is "
                 "|s6304 − s6305| / 2.", "",
                 "File prefixes: `s_` sampler correctness, `d_` distillation, `a_` distribution alignment, "
                 "`sp_` speculative decoding, `t_` task / systems analysis.", "",
                 "| File | Content | Source result fields |", "|---|---|---|"]
        esc = lambda x: x.replace("|", "\\|")
        lines += [f"| `{rel}` | {esc(what)} | {esc(src)} |" for rel, what, src in self.entries]
        lines += ["", "## Data notes", "",
                  "- The provided teacher prefix bank was generated by `scripts/prefix_banks.py`, which forces "
                  "`repetition_penalty=1.0` (the checkpoints' generation_config default of 1.1 is not applied), so it "
                  "is a valid temperature-1 target sample. `target_own` is a second, independent target-only bank "
                  "drawn with this repository's own sampler (seed offset 789). Both, together with "
                  "`exact_spec_original_gamma4`, are distributional-consistency controls; `original_draft` is a "
                  "positive control that should differ.",
                  "- Distillation KL curves are measured on each run's own training prefixes (teacher pool for "
                  "off-policy, current-student rollouts for on-policy), so their levels are not a common-prefix "
                  "comparison; the common-prefix comparison is the `a_` tables.",
                  "- Speculative 'speedup' is (target-only time per output token) / (speculative time per output "
                  "token), pooled over prompts, against each condition's own adjacent target-only runs; values "
                  "below 1 mean the speculative run is slower.",
                  "- Unit peak memory (`peak_memory_unit`) is the process peak while that unit ran and includes "
                  "every model resident in that process (the drafts listed in its setup file); the memory-probe "
                  "columns give resident weights + activation/cache increment for exactly target (+ one draft)."]
        if self.notes:
            lines += ["", "## Notes from this run (skipped or substituted inputs)", ""]
            lines += [f"- {n}" for n in self.notes]
        (self.out / "README.md").write_text("\n".join(lines) + "\n")
        print("wrote", self.out / "README.md")


# ----------------------------------------------------------------------------------------------- S: sampler


S_RUNS = (("spec_gamma1", "speculative γ=1", "not rejected"), ("spec_gamma2", "speculative γ=2", "not rejected"),
          ("spec_gamma3", "speculative γ=3", "not rejected"),
          ("spec_gamma4", "speculative γ=4 (> length, budget truncation)", "not rejected"),
          ("spec_gamma3_eos", "speculative γ=3, EOS variant (symbol 2 = EOS)", "not rejected"),
          ("target_only", "target-only reference sampler", "not rejected"),
          ("negative_control_residual_is_p_gamma2", "negative control: residual := p, γ=2", "rejected"),
          ("negative_control_residual_is_p_gamma4", "negative control: residual := p, γ=4", "rejected"),
          ("draft_only_vs_target_law", "draft-only samples vs target law", "rejected"))


def part_s(rep, root):
    mdir = root / "markov_check"
    summ = read_json(mdir / "summary.json")
    toy, alpha = summ["toy"], summ["toy"]["alpha"]
    rows = []
    for key, label, expected in S_RUNS:
        run = toy["runs"].get(key)
        if run is None:
            rep.note("S", f"markov run {key} missing")
            continue
        st = run.get("round_stats") or {}
        rows.append({"run": key, "description": label, "samples": run["n"], "cells": run["cells"], "dof": run["dof"],
                     "min_expected_count": run["min_expected"], "chi2": run["chi2"], "p_value": run["p_value"],
                     "expected_outcome": expected,
                     "observed_outcome": "rejected" if run["p_value"] < alpha else "not rejected",
                     "as_expected": (run["p_value"] < alpha) == (expected == "rejected"),
                     "accept_per_examined": st["accepted"] / st["examined"] if st else np.nan,
                     "accept_per_proposed": st["accepted"] / st["proposed"] if st else np.nan,
                     "rounds": st.get("rounds", np.nan), "bonus_tokens": st.get("bonus", np.nan),
                     "budget_truncated_tokens": st.get("truncated", np.nan),
                     "no_token_after_eos": run.get("no_token_after_eos", "")})
    hf = summ.get("hf_tiny_joint")
    if hf:
        rows.append({"run": "hf_tiny_joint", "description": f"HF plumbing: tiny Qwen2 pair, V=6 (EOS=5), γ={hf['gamma']}, "
                     f"{hf['new_tokens']} new tokens", "samples": hf["n"], "cells": hf["cells"], "dof": hf["dof"],
                     "min_expected_count": hf["min_expected"], "chi2": hf["chi2"], "p_value": hf["p_value"],
                     "expected_outcome": "not rejected",
                     "observed_outcome": "rejected" if hf["p_value"] < alpha else "not rejected",
                     "as_expected": hf["p_value"] >= alpha, "accept_per_examined": hf["accept_per_examined"],
                     "accept_per_proposed": np.nan, "rounds": np.nan, "bonus_tokens": np.nan,
                     "budget_truncated_tokens": np.nan, "no_token_after_eos": ""})
    df = pd.DataFrame(rows)
    md = df[["description", "samples", "cells", "dof", "chi2", "p_value", "expected_outcome", "observed_outcome",
             "accept_per_examined", "bonus_tokens"]].copy()
    md["chi2"] = md["chi2"].map(lambda x: f"{x:.1f}")
    md["p_value"] = md["p_value"].map(lambda x: "<1e-300" if x == 0 else f"{x:.3g}")
    rep.table(df, "s_markov_chi2", "Joint-sequence Pearson χ² checks of the exact sampler (α = 0.01)",
              "markov_check/summary.json: toy.runs.<run>.{chi2,dof,p_value,n,cells,min_expected,round_stats,"
              "no_token_after_eos}, hf_tiny_joint", md=md,
              preface=f"Toy chain: V={toy['vocab']} symbols, length {toy['length']}, position-dependent first-order "
                      f"Markov target and draft (mean row-wise TV {toy['mean_rowwise_tv']:.3f}; joint-law TV "
                      f"{toy['draft_joint_law_tv_to_target']:.3f}); {toy['n_samples']:,} fixed-seed sequences per run; "
                      f"all joint sequences are cells (no pooling). Overall all_pass = {summ['all_pass']}.")

    # joint sequence probabilities: exact vs empirical, and standardized residuals
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.3))
    show = (("spec_gamma2", "#1f77b4", "o"), ("spec_gamma4", "#2ca02c", "s"), ("target_only", "0.3", "x"),
            ("negative_control_residual_is_p_gamma2", "#d62728", "^"),
            ("negative_control_residual_is_p_gamma4", "#ff7f0e", "v"))
    for key, color, marker in show:
        f = mdir / f"joint_{key}.jsonl.gz"
        if not f.exists():
            continue
        tab = sorted(read_jsonl(f), key=lambda r: -r["exact_prob"])
        exp = np.array([r["exact_prob"] for r in tab])
        emp = np.array([r["empirical_freq"] for r in tab])
        n = toy["n_samples"]
        z = (emp - exp) * n / np.sqrt(exp * n)
        run = toy["runs"][key]
        label = f"{key.replace('negative_control_residual_is_p', 'neg. ctrl')}: χ²={run['chi2']:.0f}, p={run['p_value']:.2g}"
        axes[0].scatter(exp, emp, s=12, color=color, marker=marker, label=label, alpha=0.8)
        axes[1].plot(np.arange(len(z)), z, marker=marker, ms=3, lw=0.8, color=color, label=key)
    lim = [5e-3, 0.3]
    axes[0].plot(lim, lim, "k--", lw=0.7)
    axes[0].set(xscale="log", yscale="log", xlabel="exact joint probability", ylabel="empirical frequency",
                title=f"(a) 27 joint sequences, n = {toy['n_samples']:,} per run")
    axes[0].legend(loc="upper left")
    axes[1].axhspan(-2.58, 2.58, color="0.85", alpha=0.6, lw=0)
    axes[1].set_yscale("symlog", linthresh=3)
    ticks = [-100, -30, -10, -3, 0, 3, 10, 30, 100]
    axes[1].set_yticks(ticks, [str(t) for t in ticks])
    axes[1].set(xlabel="joint sequence (sorted by exact probability)", ylabel="(observed − expected) / √expected",
                title="(b) standardized cell residuals (band: |z| < 2.58)")
    rep.figure(fig, "s_markov_joint.png", "Toy Markov check: exact vs empirical joint-sequence frequencies",
               "markov_check/joint_<run>.jsonl.gz: exact_prob, empirical_freq; summary.json toy.runs.<run>.chi2/p_value")

    # cache / bonus / EOS / split-prefill / log-prob checks
    c = summ["cache"]
    tol = c["tolerance_prob"]
    logp_tol = 1e-3 if tol < 1e-3 else 0.15
    rows = []
    for m in ("target", "draft"):
        s = c[f"split_prefill_{m}"]
        rows.append({"check": f"split prefill ({m})", "measured": f"max |Δp| = {s['max_abs_prob_diff']:.3g}; argmax agree "
                     f"= {s['argmax_agree']}; cache len {s['cache_len']} / {s['len']}",
                     "criterion": f"max |Δp| < {tol} vs one full forward (prefill, then chunks 1, 3, rest)",
                     "pass": s["max_abs_prob_diff"] < tol and s["cache_len"] == s["len"]})
    for m in ("target", "draft"):
        s = c[f"rollback_{m}"]
        rows.append({"check": f"cache rollback ({m})", "measured": f"len {s['cache_len_before']} → crop "
                     f"{s['cache_len_after_crop']} (exp. {s['expected_after_crop']}) → {s['cache_len_final']} (exp. "
                     f"{s['expected_final']}); max |Δp| = {s['max_abs_prob_diff']:.3g}",
                     "criterion": f"lengths exact and max |Δp| < {tol} vs fresh forward on corrected sequence",
                     "pass": s["cache_len_after_crop"] == s["expected_after_crop"] and
                     s["cache_len_final"] == s["expected_final"] and s["max_abs_prob_diff"] < tol})
    for g in (2, 4):
        s = c[f"sampler_logp_gamma{g}"]
        rows.append({"check": f"sampler-internal target log-probs (γ={g})",
                     "measured": f"{s['tokens']} tokens, {s['rounds']} rounds; max |Δlog p| = {s['max_abs_logp_diff']:.3g}"
                                 f", median {s['median_abs_logp_diff']:.2g}",
                     "criterion": f"max |Δlog p| < {logp_tol} (FP16) vs fresh full forward",
                     "pass": s["max_abs_logp_diff"] < logp_tol})
    s = c["identical_draft_gamma4"]
    rows.append({"check": "identical draft = target, γ=4 (full acceptance + bonus token)",
                 "measured": f"accept/proposed = {s['accept_per_proposed']:.3f}; bonus rounds {s['bonus_rounds']}/"
                             f"{s['rounds']}; target passes {s['target_passes']} (exp. {s['expected_passes']}); "
                             f"{s['tokens']} tokens", "criterion": "every proposal accepted, bonus every round, "
                             "passes = ceil(max_new/(γ+1))", "pass": s["ok"]})
    s = c["eos"]
    rows.append({"check": "EOS stopping (every token declared EOS)",
                 "measured": f"speculative {s['spec_tokens']} token(s), stop={s['spec_stop']}; target-only "
                             f"{s['target_tokens']} token(s), stop={s['target_stop']}",
                 "criterion": "both stop after exactly one token with reason eos", "pass": s["ok"]})
    eos_run = toy["runs"].get("spec_gamma3_eos", {})
    rows.append({"check": "toy EOS variant: no token emitted after EOS",
                 "measured": f"no_token_after_eos = {eos_run.get('no_token_after_eos')}",
                 "criterion": "true over 100,000 sequences", "pass": bool(eos_run.get("no_token_after_eos"))})
    models = summ.get("models", {})
    rep.table(pd.DataFrame(rows), "s_cache_checks", "Real-model cache, bonus-token, EOS and split-prefill checks",
              "markov_check/summary.json: cache.{split_prefill_*,rollback_*,sampler_logp_gamma*,identical_draft_gamma4,"
              "eos,tolerance_prob,all_pass}, toy.runs.spec_gamma3_eos.no_token_after_eos",
              preface=f"Models: target {get(models, 'target', 'repo')}, draft {get(models, 'draft', 'repo')} (FP16 on "
                      f"T4; probability tolerance {tol}). cache.all_pass = {c['all_pass']}.")


# ----------------------------------------------------------------------------------------------- D: distillation


def load_distill(rep, root):
    runs = {}
    for r in TRAINED:
        d = root / "distill" / r
        if (d / "summary.json").exists():
            runs[r] = {"summary": read_json(d / "summary.json"),
                       "curve": read_jsonl(d / "curve.jsonl.gz") if (d / "curve.jsonl.gz").exists() else []}
        else:
            rep.note("D", f"distill run {r} missing")
    return runs


def merge_jobs(root):
    jobs = {}
    for label, name in (("job_a", "summary.json"), ("job_b", "summary_job_b.json")):
        f = root / "merge" / name
        if f.exists():
            jobs[label] = read_json(f)
    return jobs


def part_d(rep, root):
    runs = load_distill(rep, root)
    if not runs:
        return
    pool_f = root / "distill" / "teacher_pool" / "summary.json"
    pool = read_json(pool_f) if pool_f.exists() else None
    merges = merge_jobs(root)

    # curves
    long = []
    for r, v in runs.items():
        for c in v["curve"]:
            long.append({"run": r, "method": method_of(r), "seed": seed_of(r), **c})
    curves = pd.DataFrame(long)
    for col in ("kl", "grad_norm_preclip", "loss_scale"):     # non-finite values are stored as strings
        curves[col] = curves[col].map(num)
    rep.table(curves, "d_kl_curves", "Per-update training KL (forward KL, mean over the update's teacher-scored tokens)",
              "distill/<run>/curve.jsonl.gz: update, tokens, math_tokens, short_tokens, update_tokens, kl, "
              "grad_norm_preclip, skipped, loss_scale, lr, elapsed_s",
              md=curves.groupby("run").agg(updates=("update", "max"), tokens=("tokens", "max"),
                                           first_kl=("kl", "first"), last_kl=("kl", "last"),
                                           mean_kl_last10=("kl", lambda x: x.tail(10).mean()),
                                           max_grad_norm=("grad_norm_preclip", "max"),
                                           skipped=("skipped", "sum")).reset_index())
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.1))
    smooth = 9
    for r in runs:
        sub = curves[curves.run == r]
        x = sub.tokens / 1000
        ls = "-" if seed_of(r) == 6304 else "--"
        axes[0].plot(x, sub.kl, color=COLOR[r], lw=0.5, alpha=0.3)
        axes[0].plot(x, sub.kl.rolling(smooth, center=True, min_periods=1).mean(), color=COLOR[r], ls=ls, lw=1.3,
                     label=f"{r} ({len(sub)} updates)")
    axes[0].set(xlabel="cumulative teacher-scored tokens (thousands)", ylabel="KL(p_T‖q_φ) per token [nats]",
                title=f"(a) training KL on own prefixes (faint: per update; line: {smooth}-update mean)")
    axes[0].legend()
    for s in SEEDS:
        off, on = curves[curves.run == f"offpolicy_s{s}"], curves[curves.run == f"onpolicy_s{s}"]
        if len(off) and len(on):
            m = off.merge(on, on="update", suffixes=("_off", "_on"))
            d = (m.kl_on - m.kl_off).rolling(smooth, center=True, min_periods=1).mean()
            axes[1].plot(m.tokens_off / 1000, d, color="k", ls="-" if s == 6304 else "--", lw=1.1, label=f"seed {s}")
    axes[1].axhline(0, color="0.5", lw=0.7)
    axes[1].set(xlabel="cumulative teacher-scored tokens (thousands)", ylabel="Δ KL, on-policy − off-policy [nats]",
                title=f"(b) paired by update index (256 tokens each), {smooth}-update mean")
    axes[1].legend()
    rep.figure(fig, "d_kl_curves.png", "Paired loss vs teacher-scored-token curves, off- vs on-policy, both seeds",
               "distill/<run>/curve.jsonl.gz: tokens, kl, update")

    # parameter counts
    p = next(iter(runs.values()))["summary"]["params"]
    params = pd.DataFrame([
        {"component": "target / teacher (Qwen2.5-1.5B-Instruct)", "parameters": p["teacher"], "trainable": 0},
        {"component": "student backbone (Qwen2.5-0.5B-Instruct, frozen FP16)", "parameters": p["student_backbone"],
         "trainable": 0},
        {"component": "LoRA adapter (r=8, α=16, q/k/v/o_proj, FP32)", "parameters": p["adapter_trainable"],
         "trainable": p["adapter_trainable"]}])
    params["fraction_of_student_backbone"] = params.parameters / p["student_backbone"]
    rep.table(params, "d_params", "Model and adapter parameter counts",
              "distill/<run>/summary.json: params.{teacher,student_backbone,adapter_trainable} (identical across runs)")

    # cost table
    rows = []
    if pool:
        rows.append({"run": "teacher_pool (shared, off-policy)", "teacher_rollout_s": pool["teacher_generation_seconds"],
                     "presentations": pool["records"], "unique_prompts": sum(pool["unique_prompts"].values()),
                     "eos": pool["terminations"]["eos"], "length_cap": pool["terminations"]["length"],
                     "quota_cut": pool["terminations"]["quota"],
                     "mean_resp_tokens_math": pool["mean_response_tokens"]["math"],
                     "mean_resp_tokens_short": pool["mean_response_tokens"]["short"],
                     "peak_alloc_mb": pool["peak_allocated_mb"], "peak_reserved_mb": pool["peak_reserved_mb"]})
    for r, v in runs.items():
        s, sec = v["summary"], v["summary"]["seconds"]
        merge_s = [get(j, "adapters", r, "merge_seconds") for j in merges.values()]
        merge_s = [m for m in merge_s if m is not None]
        own = sec["teacher_scoring"] + sec["student_rollout"] + sec["backward_update"] + (merge_s[0] if merge_s else 0)
        rows.append({"run": r, "teacher_rollout_s": sec["teacher_generation_pool"],
                     "student_rollout_s": sec["student_rollout"], "teacher_scoring_s": sec["teacher_scoring"],
                     "backward_update_s": sec["backward_update"],
                     "merge_s_job_a": merge_s[0] if merge_s else np.nan,
                     "merge_s_job_b": merge_s[1] if len(merge_s) > 1 else np.nan,
                     "run_wall_s": sec["run_wall"], "own_cost_s": own,
                     "total_with_full_pool_s": own + sec["teacher_generation_pool"],
                     "teacher_scored_math": s["teacher_scored_tokens"]["math"],
                     "teacher_scored_short": s["teacher_scored_tokens"]["short"],
                     "optimizer_updates": s["optimizer_updates"], "skipped_updates": s["skipped_updates"],
                     "presentations": s["presentations"], "unique_prompts": s["unique_prompts"],
                     "eos": s["terminations"]["eos"], "length_cap": s["terminations"]["length"],
                     "quota_cut": s["terminations"]["quota"],
                     "mean_resp_tokens_math": s["mean_response_tokens"]["math"],
                     "mean_resp_tokens_short": s["mean_response_tokens"]["short"],
                     "peak_alloc_mb": s["peak_allocated_mb"], "peak_reserved_mb": s["peak_reserved_mb"],
                     "first_update_kl": s["first_kl"], "final_update_kl": s["final_kl"]})
    cost = pd.DataFrame(rows)
    md_cols = ["run", "teacher_rollout_s", "student_rollout_s", "teacher_scoring_s", "backward_update_s",
               "merge_s_job_a", "merge_s_job_b", "own_cost_s", "total_with_full_pool_s", "optimizer_updates",
               "skipped_updates", "presentations", "quota_cut", "peak_alloc_mb"]
    rep.table(cost, "d_cost", "Distillation cost: wall-clock seconds by component, optimizer updates and peak memory",
              "distill/<run>/summary.json: seconds.{teacher_generation_pool,student_rollout,teacher_scoring,"
              "backward_update,run_wall}, optimizer_updates, skipped_updates, presentations, unique_prompts, "
              "terminations, mean_response_tokens, teacher_scored_tokens, peak_allocated_mb, peak_reserved_mb, "
              "first_kl, final_kl; distill/teacher_pool/summary.json; merge/summary.json and summary_job_b.json: "
              "adapters.<run>.merge_seconds", md=cost[[c for c in md_cols if c in cost]],
              preface="own_cost_s = teacher scoring + student rollout + backward/update + merge (job A). "
                      "teacher_rollout_s for an off-policy run is the one shared teacher pool (counted in full per run "
                      "in total_with_full_pool_s). backward_update_s includes the optimizer step. Quotas: 30,000 math "
                      "+ 10,000 short-form teacher-scored tokens per run; one update per 256 tokens.")


def part_d_seeds(rep, root):
    """Training-seed variation across every downstream measure."""
    runs = load_distill(rep, root)
    align_f, spec_f, qual_f = (root / "align" / "summary.json", root / "spec_final" / "summary.json",
                               root / "quality" / "summary.json")
    align = read_json(align_f) if align_f.exists() else None
    spec = read_json(spec_f) if spec_f.exists() else None
    qual = read_json(qual_f) if qual_f.exists() else None
    measures = []

    def add(label, fn, source):
        measures.append((label, fn, source))

    add("training KL, mean of last 10 updates [nats]",
        lambda r: np.mean([c["kl"] for c in runs[r]["curve"][-10:]]) if r in runs else np.nan, "distill curve")
    for bank in ("teacher", "target_own", "exact_spec_original_gamma4"):
        for m in ("fkl", "accept"):
            add(f"{bank} bank: {METRIC_LABEL[m]}", lambda r, b=bank, m=m: num(get(align, "tables", "bank", b, r, m)),
                "align/summary.json tables.bank")
    for g in GAMMAS:
        add(f"speculative γ={g}: accepted/examined",
            lambda r, g=g: num(get(spec, "conditions", f"{r}|g{g}", "speculative", "accept_per_examined")),
            "spec_final conditions")
        add(f"speculative γ={g}: measured speedup",
            lambda r, g=g: num(get(spec, "conditions", f"{r}|g{g}", "measured_speedup", "speedup")),
            "spec_final conditions")
    for w, f in (("math", "accuracy"), ("familiar", "format_compliance"), ("heldout", "format_compliance")):
        add(f"standalone {WL_LABEL[w]}: {f}", lambda r, w=w, f=f: num(get(qual, "models", r, w, f)), "quality")
    rows = []
    for label, fn, source in measures:
        for meth in METHODS:
            a, b = fn(f"{meth}_s6304"), fn(f"{meth}_s6305")
            rows.append({"measure": label, "method": meth, "s6304": a, "s6305": b, "seed_mean": (a + b) / 2,
                         "half_range": abs(a - b) / 2, "source": source})
    rep.table(pd.DataFrame(rows), "d_seed_variation", "Training-seed variation (6304 vs 6305) per method",
              "distill/<run>/curve.jsonl.gz kl; align/summary.json tables.bank.<bank>.<draft>; spec_final/summary.json "
              "conditions.<draft>|g<γ>.{speculative.accept_per_examined,measured_speedup.speedup}; "
              "quality/summary.json models.<draft>.<workload>")


# ----------------------------------------------------------------------------------------------- A: alignment


def metric_rows(table, keyname):
    rows = []
    for key, block in table.items():
        parts = key.split("|")
        for d in DRAFTS:
            if block.get(d):
                rows.append({**dict(zip(keyname, parts)), "draft": d, "n_prefixes": block["n"],
                             **{m: block[d][m] for m in ALIGN_METRICS}})
    return pd.DataFrame(rows)


def part_a(rep, root, resamples):
    adir = root / "align"
    summ = read_json(adir / "summary.json")
    t = summ["tables"]
    src = "align/summary.json tables"
    bank = metric_rows(t["bank"], ("bank",))
    bank["bank_type"] = bank.bank.map(lambda b: "shared" if b in SHARED_BANKS else "student own-rollout")
    fmt = lambda df: df.assign(**{m: df[m].map(lambda x: f"{x:.4f}") for m in ALIGN_METRICS})
    shared = bank[bank.bank.isin(SHARED_BANKS)]
    rep.table(shared, "a_shared_banks", "Common-prefix alignment on the shared prefix banks (token-weighted means)",
              f"{src}.bank.<bank>.<draft>.{{fkl,rkl,tv,greedy_agree,accept}}, .n", md=fmt(shared),
              preface="Every draft is evaluated on the same saved prefix IDs of each bank (positions 1-192, course "
                      "position rule); p = target at temperature 1, full 151,936-token vocabulary, FP32.")
    student = bank[~bank.bank.isin(SHARED_BANKS)]
    rep.table(student, "a_student_banks", "Cross-evaluation on each trained student's own frozen rollout bank",
              f"{src}.bank.student_<run>.<draft>", md=fmt(student),
              preface="Bank student_<run> holds prefixes sampled from that merged student (seed offset 1001-1004); "
                      "every draft, including the other trained students, is scored on the same prefixes.")

    # method summary (seed mean ± half-range)
    rows = []
    for b in SHARED_BANKS + STUDENT_BANKS:
        blk = t["bank"].get(b)
        if not blk:
            continue
        for m in ALIGN_METRICS:
            row = {"bank": b, "metric": m, "n_prefixes": blk["n"], "original": blk["original"][m]}
            for meth in METHODS:
                a, c = blk[f"{meth}_s6304"][m], blk[f"{meth}_s6305"][m]
                row[f"{meth}_seed_mean"], row[f"{meth}_half_range"] = (a + c) / 2, abs(a - c) / 2
            rows.append(row)
    ms = pd.DataFrame(rows)
    md = ms[["bank", "metric", "n_prefixes"]].copy()
    md["original"] = ms.original.map(lambda x: f"{x:.4f}")
    for meth in METHODS:
        md[meth] = [f"{a:.4f} ± {h:.4f}" for a, h in zip(ms[f"{meth}_seed_mean"], ms[f"{meth}_half_range"])]
    rep.table(ms, "a_method_summary", "Original vs off-policy vs on-policy per bank (seed mean ± half-range)",
              f"{src}.bank; align/summary.json seed_dispersion", md=md)

    # bootstrap: trained vs original (stored) and on-policy vs off-policy (recomputed from per-prefix rows)
    rows = []
    for key, v in summ["trained_vs_original_bootstrap"].items():
        b, d, m = key.split("|")
        rows.append({"bank": b, "comparison": f"{d} − original", "metric": m, "diff": v["diff"], "ci_lo": v["ci95"][0],
                     "ci_hi": v["ci95"][1], "prompts": v["prompts"], "resamples": v["resamples"],
                     "excludes_0": excludes_zero(v)})
    per = read_jsonl(adir / "per_example.jsonl.gz")
    groups = defaultdict(lambda: defaultdict(list))
    for r in per:
        groups[r["bank"]][r["prompt_id"]].append(r["metrics"])
    pairs = [((f"offpolicy_s{s}",), (f"onpolicy_s{s}",), f"onpolicy_s{s} − offpolicy_s{s}") for s in SEEDS]
    pairs += [(("offpolicy_s6304", "offpolicy_s6305"), ("onpolicy_s6304", "onpolicy_s6305"),
               "on-policy − off-policy (seed means)")]

    def prompt_sum(prefix_metrics, drafts, m):
        """Sum over a prompt's prefixes of the metric, averaged over `drafts` (one draft, or both seeds)."""
        return sum(np.mean([x[d][m] for d in drafts]) for x in prefix_metrics)

    for b, prompts in sorted(groups.items()):
        pids = sorted(prompts)
        counts = [len(prompts[p]) for p in pids]
        for a, c, label in pairs:
            for m in ("accept", "fkl"):
                sa = [prompt_sum(prompts[p], a, m) for p in pids]
                sb = [prompt_sum(prompts[p], c, m) for p in pids]
                v = cluster_bootstrap(sa, sb, counts, resamples)
                rows.append({"bank": b, "comparison": label, "metric": m, "diff": v["diff"], "ci_lo": v["ci95"][0],
                             "ci_hi": v["ci95"][1], "prompts": v["prompts"], "resamples": v["resamples"],
                             "excludes_0": excludes_zero(v)})
    boot = pd.DataFrame(rows)
    md = boot.assign(diff_ci=[f"{d:+.4f} [{lo:+.4f}, {hi:+.4f}]" for d, lo, hi in zip(boot["diff"], boot.ci_lo,
                                                                                     boot.ci_hi)])
    rep.table(boot, "a_bootstrap", "Prompt-cluster bootstrap of token-weighted alignment differences",
              "align/summary.json trained_vs_original_bootstrap; on/off-policy rows recomputed from "
              "align/per_example.jsonl.gz metrics.<draft>.{accept,fkl}",
              md=md[["bank", "comparison", "metric", "diff_ci", "prompts", "excludes_0"]],
              preface=f"Resampling unit: prompt (all saved prefixes of a prompt move together); token-weighted means; "
                      f"{resamples} resamples for recomputed rows. accept = 1 − TV (higher is better); fkl = forward KL "
                      "(lower is better).")

    # breakdowns
    wl = metric_rows(t["bank_workload"], ("bank", "workload"))
    rep.table(wl, "a_by_workload", "Alignment by workload (math / familiar extraction / held-out extraction)",
              f"{src}.bank_workload.<bank>|<workload>.<draft>",
              md=fmt(wl[wl.bank.isin(SHARED_BANKS)]),
              preface="Markdown shows the shared banks; the CSV also contains the student own-rollout banks.")
    pos = metric_rows(t["bank_bin"], ("bank", "position_bin"))
    rep.table(pos, "a_by_position", "Alignment by response-position bin",
              f"{src}.bank_bin.<bank>|<bin>.<draft>", md=fmt(pos[pos.bank.isin(SHARED_BANKS)]),
              preface="Bins [1,16], [17,32], [33,64] are the diagnostic short-response positions; [65,192] is the "
                      "long-response bank. Markdown shows the shared banks; the CSV also has the student banks.")
    wlpos = metric_rows(t["bank_workload_bin"], ("bank", "workload", "position_bin"))
    rep.table(wlpos, "a_by_workload_position", "Alignment by bank × workload × position bin (CSV detail)",
              f"{src}.bank_workload_bin", md=fmt(wlpos[wlpos.bank == "teacher"]),
              preface="Markdown shows the teacher bank only.")

    # figures: cross-evaluation heatmap
    banks = [b for b in SHARED_BANKS + STUDENT_BANKS if b in t["bank"]]
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.6))
    for ax, m, cmap in ((axes[0], "accept", "viridis"), (axes[1], "fkl", "magma_r")):
        mat = np.array([[t["bank"][b][d][m] for d in DRAFTS] for b in banks])
        im = ax.imshow(mat, cmap=cmap, aspect="auto")
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                r, g, b, _ = im.cmap(im.norm(mat[i, j]))
                ax.text(j, i, f"{mat[i, j]:.3f}", ha="center", va="center", fontsize=6.3,
                        color="w" if 0.299 * r + 0.587 * g + 0.114 * b < 0.5 else "k")
        ax.set_xticks(range(len(DRAFTS)), [d.replace("_", "\n") for d in DRAFTS], fontsize=6.5)
        ax.set_yticks(range(len(banks)), [f"{BANK_LABEL[b]} (n={t['bank'][b]['n']})" for b in banks], fontsize=6.5)
        ax.axhline(len([b for b in banks if b in SHARED_BANKS]) - 0.5, color="w", lw=2)
        ax.grid(False)
        ax.set_title(f"{'(a)' if m == 'accept' else '(b)'} {METRIC_LABEL[m]}")
        fig.colorbar(im, ax=ax, shrink=0.8)
    fig.suptitle("Rows: prefix bank (above line: shared; below: each student's own rollouts). Columns: evaluated "
                 "draft. Token-weighted means over n saved prefixes.", fontsize=7.5)
    rep.figure(fig, "a_cross_eval_heatmap.png", "Expected acceptance and forward KL: shared banks and student "
               "own-rollout cross-evaluation", f"{src}.bank.<bank>.<draft>.{{accept,fkl}}, .n")

    # by workload, shared banks
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.0))
    width = 0.16
    for col, w in enumerate(WORKLOADS):
        for row, m in enumerate(("accept", "fkl")):
            ax = axes[row, col]
            for k, d in enumerate(DRAFTS):
                vals = [num(get(t, "bank_workload", f"{b}|{w}", d, m)) for b in SHARED_BANKS]
                ax.bar(np.arange(len(SHARED_BANKS)) + (k - 2) * width, vals, width, color=COLOR[d], label=d)
            ns = [get(t, "bank_workload", f"{b}|{w}", "n") for b in SHARED_BANKS]
            ax.set_xticks(range(len(SHARED_BANKS)), [f"{BANK_SHORT[b]}\nn={n}" for b, n in zip(SHARED_BANKS, ns)],
                          fontsize=6.3)
            ax.set_ylabel(METRIC_LABEL[m])
            if m == "accept":
                ax.set_ylim(0.7, 0.95)
            ax.set_title(f"{WL_LABEL[w]}")
    legend_drafts(fig, loc="outside upper center", ncol=5)
    rep.figure(fig, "a_by_workload.png", "Alignment by workload on the shared banks",
               f"{src}.bank_workload.<bank>|<workload>.<draft>.{{accept,fkl}}, .n")

    # by position, shared banks
    fig, axes = plt.subplots(2, 4, figsize=(10.5, 4.8))
    for col, b in enumerate(SHARED_BANKS):
        for row, m in enumerate(("accept", "fkl")):
            ax = axes[row, col]
            for d in DRAFTS:
                ax.plot(range(len(POS_BINS)), [num(get(t, "bank_bin", f"{b}|{p}", d, m)) for p in POS_BINS],
                        marker="o", ms=3, color=COLOR[d], label=d, ls="--" if d.endswith("6305") else "-")
            ns = [get(t, "bank_bin", f"{b}|{p}", "n") for p in POS_BINS]
            ax.set_xticks(range(len(POS_BINS)), [f"{p}\nn={n}" for p, n in zip(POS_BINS, ns)], fontsize=6)
            ax.set_ylabel(METRIC_LABEL[m])
            ax.set_title(BANK_LABEL[b])
    axes[1, 0].set_xlabel("response position bin (n = saved prefixes)")
    legend_drafts(fig, loc="outside upper center", ncol=5)
    rep.figure(fig, "a_by_position.png", "Alignment by response-position bin on the shared banks",
               f"{src}.bank_bin.<bank>|<bin>.<draft>.{{accept,fkl}}, .n")

    # consistency check
    rows = []
    for pair, res in summ["consistency"].items():
        a, b = pair.split("_vs_")
        for stat in ("target_entropy", "original_tv", "response_length"):
            v = res[stat]
            rows.append({"bank_a": a, "bank_b": b, "statistic": stat, "mean_diff_b_minus_a": v["diff"],
                         "ci_lo": v["ci95"][0], "ci_hi": v["ci95"][1], "prompts": v["prompts"],
                         "ci_covers_0": v["covers_zero"],
                         "role": "positive control (should differ)" if "original_draft" in (a, b)
                         else "consistency control (same target law)"})
        rates = res["eos_before_192_rate"]
        rows.append({"bank_a": a, "bank_b": b, "statistic": "eos_before_192_rate (a, b)",
                     "mean_diff_b_minus_a": rates[b] - rates[a], "ci_lo": np.nan, "ci_hi": np.nan,
                     "prompts": res["response_length"]["prompts"], "ci_covers_0": "",
                     "role": f"a={rates[a]:.3f}, b={rates[b]:.3f}"})
    cons = pd.DataFrame(rows)
    rep.table(cons, "a_consistency", "Target-vs-speculative distributional-consistency check (prompt-paired)",
              "align/summary.json consistency.<a>_vs_<b>.{target_entropy,original_tv,response_length,"
              "eos_before_192_rate}",
              preface="Per prompt: mean target entropy and mean original-draft TV over saved positions ≤ 64, and the "
                      "full sampled response length (cap 192); difference = bank b − bank a, bootstrap over 120 "
                      "prompts. The provided teacher bank uses repetition_penalty 1.0 (see README), so teacher, "
                      "target_own and exact_spec_original_gamma4 all sample the target law.")

    # disagreements
    dis = read_jsonl(adir / "disagreements.jsonl") if (adir / "disagreements.jsonl").exists() else []
    lines = ["# Aligned prefix-level disagreements (teacher bank)", "",
             f"{summ.get('disagreement_selection', '')}. Shown: the first 10. Top-3 next-token probabilities per "
             "model; TV per draft. Prefix text is the last 12 response tokens.", ""]
    for i, r in enumerate(dis[:10], 1):
        tv = ", ".join(f"{d} {r['metrics'][d]['tv']:.3f}" for d in DRAFTS)
        lines += [f"## {i}. {r['prompt_id']} ({WL_LABEL[r['workload']]}), position {r['position']}", "",
                  f"Prefix tail: `{r['prefix_tail']!r}`  ", f"Target entropy {r['target_entropy']:.3f} nats; TV: {tv}", "",
                  "| model | top-3 next tokens |", "|---|---|"]
        for mname in ("target",) + DRAFTS:
            lines.append(f"| {mname} | " + "; ".join(f"`{tok!r}` {p:.3f}" for tok, p in r["top3"][mname]) + " |")
        lines.append("")
    rep.text("a_disagreements.md", "\n".join(lines), "Small collection of aligned prefix-level disagreements",
             "align/disagreements.jsonl: prompt_id, workload, position, prefix_tail, target_entropy, metrics, top3")


# ----------------------------------------------------------------------------------------------- SP: speculative


def load_units(rep, sdir):
    units = defaultdict(list)
    for f in sorted((sdir / "units").glob("*.jsonl.gz")):
        kind, rest = f.name.split("_", 1)
        name, g, _ = rest.rsplit("_", 2)
        units[(kind, name, int(g[1:]))] += read_jsonl(f)
    if not units:
        rep.note("SP", f"no unit files in {sdir / 'units'}")
    return units


def probe_memory(setups, draft, gamma):
    for s in setups.values():
        mem = s.get("memory") or {}
        if f"draft_weights_mb|{draft}" in mem:
            return {"probe_target_only_mb": mem["target_weights_mb"] + mem["target_only_increment_mb"],
                    "probe_spec_mb": mem["target_weights_mb"] + mem[f"draft_weights_mb|{draft}"] +
                    mem[f"spec_increment_mb|{draft}|g{gamma}"],
                    "draft_weights_mb": mem[f"draft_weights_mb|{draft}"]}
    return {}


def condition_rows(summ, units, kind="primary"):
    rows = []
    for key, c in summ["conditions"].items():
        d, g = c["draft"], c["gamma"]
        sp, tg = c["speculative"], c["target_only_adjacent"]
        spec_rows = [r for r in units.get((kind, d, g), []) if r["mode"] == "spec"]
        peaks = [r["peak_memory_unit"] for r in spec_rows if r.get("peak_memory_unit")]
        tp_s, tp_t = sp["time_parts_s"], tg["time_parts_s"]
        rows.append({
            "draft": d, "gamma": g, "runs": sp["runs"], "prompts": c["measured_speedup"]["prompts"],
            "accept_per_examined": sp["accept_per_examined"], "accept_per_proposed": sp["accept_per_proposed"],
            "mean_accepted_prefix": sp["mean_accepted_prefix"], "bonus_rate": sp["bonus_rate"],
            "tokens_per_round": sp["output_tokens"] / sp["rounds"],
            "target_passes_per_token": sp["target_passes_per_token"],
            "draft_passes_per_token": sp["draft_passes_per_token"],
            "spec_pooled_tokens_per_s": sp["pooled_tokens_per_s"], "spec_mean_tokens_per_s": sp["mean_tokens_per_s"],
            "target_pooled_tokens_per_s": tg["pooled_tokens_per_s"],
            "target_mean_tokens_per_s": tg["mean_tokens_per_s"],
            "spec_decode_tokens_per_s": sp["output_tokens"] / (tp_s["total"] - tp_s["prefill"]),
            "target_decode_tokens_per_s": tg["output_tokens"] / (tp_t["total"] - tp_t["prefill"]),
            "spec_mean_latency_s": sp["mean_latency_s"], "target_mean_latency_s": tg["mean_latency_s"],
            "spec_mean_prefill_s": sp["mean_prefill_s"], "target_mean_prefill_s": tg["mean_prefill_s"],
            "spec_host_overhead_s_total": tp_s.get("host_overhead", np.nan),
            "spec_mean_new_tokens": sp["mean_new_tokens"], "target_mean_new_tokens": tg["mean_new_tokens"],
            "spec_eos_rate": sp["eos_rate"], "target_eos_rate": tg["eos_rate"],
            "spec_truncation_rate": sp["truncation_rate"], "target_truncation_rate": tg["truncation_rate"],
            "speedup": c["measured_speedup"]["speedup"], "speedup_ci_lo": c["measured_speedup"]["ci95"][0],
            "speedup_ci_hi": c["measured_speedup"]["ci95"][1],
            "tok_s_spec_minus_target": c["tokens_per_s_bootstrap_spec_minus_target"]["diff"],
            "tok_s_spec_minus_target_ci_lo": c["tokens_per_s_bootstrap_spec_minus_target"]["ci95"][0],
            "tok_s_spec_minus_target_ci_hi": c["tokens_per_s_bootstrap_spec_minus_target"]["ci95"][1],
            "unit_peak_alloc_mb": max((p["peak_allocated_mb"] for p in peaks), default=np.nan),
            "unit_peak_reserved_mb": max((p["peak_reserved_mb"] for p in peaks), default=np.nan),
            "setup_file": spec_rows[0]["setup_file"] if spec_rows else "",
            **probe_memory(summ.get("setups", {}), d, g)})
    return pd.DataFrame(rows)


def part_sp(rep, root, resamples):
    sdir = root / "spec_final"
    summ = read_json(sdir / "summary.json")
    units = load_units(rep, sdir)
    df = condition_rows(summ, units)
    src = "spec_final/summary.json conditions.<draft>|g<γ>"
    md = pd.DataFrame({
        "draft": df.draft, "γ": df.gamma,
        "acc/exam": df.accept_per_examined.map("{:.3f}".format),
        "acc/prop": df.accept_per_proposed.map("{:.3f}".format),
        "acc. prefix / verif.": df.mean_accepted_prefix.map("{:.2f}".format),
        "target passes / tok": df.target_passes_per_token.map("{:.3f}".format),
        "draft passes / tok": df.draft_passes_per_token.map("{:.3f}".format),
        "spec tok/s": df.spec_pooled_tokens_per_s.map("{:.2f}".format),
        "target tok/s": df.target_pooled_tokens_per_s.map("{:.2f}".format),
        "spec latency s": df.spec_mean_latency_s.map("{:.3f}".format),
        "target latency s": df.target_mean_latency_s.map("{:.3f}".format),
        "speedup [95% CI]": [f"{s:.3f} [{lo:.3f}, {hi:.3f}]" for s, lo, hi in
                             zip(df.speedup, df.speedup_ci_lo, df.speedup_ci_hi)],
        "peak MB (probe spec / target)": [f"{a:.0f} / {b:.0f}" for a, b in
                                          zip(df.get("probe_spec_mb", np.nan), df.get("probe_target_only_mb", np.nan))],
        "unit peak MB": df.unit_peak_alloc_mb.map("{:.0f}".format)})
    rep.table(df, "sp_main", "Speculative decoding per draft × γ (120 prompts × 2 repetitions, 64-token EOS-aware cap)",
              f"{src}.{{speculative,target_only_adjacent}} pooled fields, measured_speedup, "
              "tokens_per_s_bootstrap_spec_minus_target; units/*.jsonl.gz peak_memory_unit, setup_file; "
              "setup_*.json memory", md=md,
              preface="tok/s are pooled (total output tokens / total wall time incl. prefill). Speedup = pooled target "
                      "time per token / pooled speculative time per token vs the condition's own adjacent target-only "
                      "runs; CI: bootstrap over the 120 prompts (2,000 resamples). Peak memory probe = resident "
                      "weights + activation/cache increment on the longest prompt; unit peak = process peak including "
                      "every model loaded in that process.")

    # per-round decomposition
    rows = []
    for key, c in summ["conditions"].items():
        sp, tg = c["speculative"], c["target_only_adjacent"]
        tp, tt = sp["time_parts_s"], tg["time_parts_s"]
        tok = sp["output_tokens"]
        rows.append({"draft": c["draft"], "gamma": c["gamma"], "rounds": sp["rounds"],
                     **{f"per_round_ms_{k}": sp["per_round_ms"][k] for k in TIME_PARTS},
                     "per_round_ms_sum": sum(sp["per_round_ms"][k] for k in TIME_PARTS),
                     **{f"per_token_ms_{k}": 1000 * tp[k] / tok for k in TIME_PARTS + ("prefill", "host_overhead")},
                     "spec_per_token_ms_total": 1000 * tp["total"] / tok,
                     "target_per_token_ms_total": 1000 * tt["total"] / tg["output_tokens"],
                     "target_ms_per_step": tg["target_ms_per_step"], "draft_ms_per_pass": sp["draft_ms_per_pass"],
                     "tokens_per_round": tok / sp["rounds"]})
    dec = pd.DataFrame(rows)
    rep.table(dec, "sp_time_decomposition", "Four-part per-round time decomposition (synchronized timers)",
              f"{src}.speculative.{{per_round_ms,time_parts_s,rounds,output_tokens,draft_ms_per_pass}}, "
              "target_only_adjacent.{time_parts_s,target_ms_per_step}",
              md=dec[["draft", "gamma", "rounds", "tokens_per_round"] + [f"per_round_ms_{k}" for k in TIME_PARTS] +
                     ["per_round_ms_sum", "spec_per_token_ms_total", "target_per_token_ms_total"]])
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    labels = [f"{d}, γ={g}" for d, g in zip(dec.draft, dec.gamma)]
    x = np.arange(len(dec))
    colors = dict(zip(TIME_PARTS + ("prefill", "host_overhead"), ("#4c72b0", "#dd8452", "#55a868", "#c44e52",
                                                                   "#8172b3", "0.6")))
    bottom = np.zeros(len(dec))
    for k in TIME_PARTS:
        axes[0].bar(x, dec[f"per_round_ms_{k}"], bottom=bottom, color=colors[k], label=TIME_LABEL[k])
        bottom += dec[f"per_round_ms_{k}"].to_numpy()
    for xi, b, tpr in zip(x, bottom, dec.tokens_per_round):
        axes[0].text(xi, b + 1, f"{tpr:.2f}\ntok/rnd", ha="center", fontsize=5.5)
    axes[0].set_xticks(x, labels, fontsize=6, rotation=40, ha="right")
    axes[0].set(ylabel="ms per speculative round", title="(a) per-round time (n = 240 runs per condition)")
    axes[0].set_ylim(0, bottom.max() * 1.18)
    bottom = np.zeros(len(dec))
    for k in TIME_PARTS + ("prefill", "host_overhead"):
        axes[1].bar(x - 0.2, dec[f"per_token_ms_{k}"], 0.4, bottom=bottom, color=colors[k],
                    label=TIME_LABEL.get(k, k.replace("_", " ")))
        bottom += dec[f"per_token_ms_{k}"].to_numpy()
    axes[1].bar(x + 0.2, dec.target_per_token_ms_total, 0.4, color="0.2", label="target-only (adjacent), total")
    axes[1].set_xticks(x, labels, fontsize=6, rotation=40, ha="right")
    axes[1].set(ylabel="ms per output token", title="(b) per output token: speculative (left) vs target-only (right)")
    fig.legend(*axes[1].get_legend_handles_labels(), loc="outside right center", fontsize=6.5)
    rep.figure(fig, "sp_time_decomposition.png", "Per-round and per-token time decomposition per draft × γ",
               f"{src}.speculative.{{per_round_ms,time_parts_s,output_tokens,rounds}}, "
               "target_only_adjacent.time_parts_s.total")

    # cost model
    rows = []
    for key, c in summ["conditions"].items():
        cm, g = c["cost_model"], c["gamma"]
        diag = get(summ, "diagnostic_fixed64", key, "speedup")
        rows.append({"draft": c["draft"], "gamma": g, "alpha": cm["alpha_accept_per_examined"],
                     "c_isolated": cm["isolated"]["c"], "v_isolated": cm["isolated"]["v"],
                     "cost_isolated_gamma_c_plus_v": g * cm["isolated"]["c"] + cm["isolated"]["v"],
                     "predicted_speedup_isolated": cm["isolated"]["predicted_speedup"],
                     "break_even_alpha_isolated": cm["isolated"]["break_even_alpha"],
                     "c_in_run": cm["in_run"]["c"], "v_in_run": cm["in_run"]["v"],
                     "predicted_speedup_in_run": cm["in_run"]["predicted_speedup"],
                     "break_even_alpha_in_run": cm["in_run"]["break_even_alpha"],
                     "measured_speedup": c["measured_speedup"]["speedup"],
                     "measured_ci_lo": c["measured_speedup"]["ci95"][0],
                     "measured_ci_hi": c["measured_speedup"]["ci95"][1],
                     "fixed64_diag_speedup": num(get(diag, "speedup")),
                     "fixed64_diag_ci_lo": num((get(diag, "ci95") or [None])[0]),
                     "fixed64_diag_ci_hi": num((get(diag, "ci95") or [None, None])[1]),
                     "max_possible_speedup_alpha1_isolated":
                         (g + 1) / (g * cm["isolated"]["c"] + cm["isolated"]["v"])})
    cmdf = pd.DataFrame(rows)
    md = pd.DataFrame({"draft": cmdf.draft, "γ": cmdf.gamma, "α (acc/exam)": cmdf.alpha.map("{:.3f}".format),
                       "c": cmdf.c_isolated.map("{:.3f}".format), "v_γ": cmdf.v_isolated.map("{:.3f}".format),
                       "γc+v": cmdf.cost_isolated_gamma_c_plus_v.map("{:.3f}".format),
                       "Ŝ (isolated)": cmdf.predicted_speedup_isolated.map("{:.3f}".format),
                       "Ŝ (in-run c, v)": cmdf.predicted_speedup_in_run.map("{:.3f}".format),
                       "S measured [95% CI]": [f"{s:.3f} [{lo:.3f}, {hi:.3f}]" for s, lo, hi in
                                               zip(cmdf.measured_speedup, cmdf.measured_ci_lo, cmdf.measured_ci_hi)],
                       "break-even α (isolated)": [break_even_label(x) for x in
                                                   summ_list(summ, "isolated")],
                       "break-even α (in-run)": [break_even_label(x) for x in summ_list(summ, "in_run")],
                       "S at α=1 (isolated)": cmdf.max_possible_speedup_alpha1_isolated.map("{:.3f}".format)})
    rep.table(cmdf, "sp_cost_model", "Cost model: c, v_γ, predicted vs measured speedup and break-even acceptance",
              f"{src}.cost_model.{{alpha_accept_per_examined,isolated,in_run}}, measured_speedup; "
              "diagnostic_fixed64.<key>.speedup; setup_*.json costs", md=md,
              preface="Ŝ = (1 + Σ_{j=1..γ} α^j) / (γc + v_γ). Isolated: c = draft step / target step and v_γ = "
                      "target verification of γ+1 tokens / target step, medians over 5 context lengths (setup_*.json). "
                      "In-run: c and v from the benchmark's own timers relative to the adjacent target-only step. "
                      "Break-even α solves 1 + Σ α^j = γc + v; 'none' = no α ≤ 1 reaches the cost.")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.3))
    for g in GAMMAS:
        sub = cmdf[cmdf.gamma == g]
        xs = np.arange(len(sub)) + (-0.12 if g == 2 else 0.12)
        for xi, (_, r) in zip(xs, sub.iterrows()):
            axes[0].errorbar(xi, r.measured_speedup, yerr=[[r.measured_speedup - r.measured_ci_lo],
                                                          [r.measured_ci_hi - r.measured_speedup]],
                             fmt=GAMMA_MARKER[g], color=COLOR[r.draft], ms=4, capsize=2)
            axes[0].plot(xi, r.predicted_speedup_isolated, marker="_", color="k", ms=9)
            axes[1].errorbar(r.predicted_speedup_isolated, r.measured_speedup,
                             yerr=[[r.measured_speedup - r.measured_ci_lo], [r.measured_ci_hi - r.measured_speedup]],
                             fmt=GAMMA_MARKER[g], color=COLOR[r.draft], ms=4, capsize=2)
            axes[1].scatter(r.predicted_speedup_in_run, r.measured_speedup, marker=GAMMA_MARKER[g],
                            facecolor="none", edgecolor=COLOR[r.draft], s=18)
    axes[0].axhline(1, color="0.4", lw=0.8, ls=":")
    axes[0].set_xticks(range(len(DRAFTS)), [d.replace("_", "\n") for d in DRAFTS], fontsize=6.5)
    axes[0].set(ylabel="speedup vs adjacent target-only", title="(a) measured, 95% CI, 120 prompts × 2 reps\n"
                "(○ γ=2, □ γ=4; black dash = isolated Ŝ)")
    lo = min(cmdf[["measured_ci_lo", "predicted_speedup_isolated", "predicted_speedup_in_run"]].min()) - 0.02
    hi = max(cmdf[["measured_ci_hi", "predicted_speedup_isolated", "predicted_speedup_in_run"]].max()) + 0.02
    axes[1].plot([lo, hi], [lo, hi], "k--", lw=0.7)
    axes[1].axhline(1, color="0.4", lw=0.8, ls=":")
    axes[1].set(xlim=(lo, hi), ylim=(lo, hi), xlabel="predicted Ŝ (filled: isolated c, v; hollow: in-run c, v)",
                ylabel="measured speedup", title="(b) measured vs cost-model prediction")
    legend_drafts(axes[1], loc="upper left")
    rep.figure(fig, "sp_speedup.png", "Measured speedup with CIs and measured vs predicted speedup",
               f"{src}.measured_speedup, cost_model.{{isolated,in_run}}.predicted_speedup")

    # paired bootstrap between drafts (recomputed from units with common.stats.paired_bootstrap)
    sp_rows = {(d, g): [r for r in units.get(("primary", d, g), []) if r["mode"] == "spec"]
               for d in DRAFTS for g in GAMMAS}
    for rows_ in sp_rows.values():
        for r in rows_:
            r["target_passes_per_token"] = r["target_passes"] / max(r["new_tokens"], 1)

    def prompt_means(spec, field):
        if isinstance(spec[0], tuple):     # seed mean: average of the per-prompt means of both seeds
            a, b = (prompt_means(s, field) for s in spec)
            return {p: (a[p] + b[p]) / 2 for p in set(a) & set(b)}
        return per_prompt(sp_rows[spec], field)

    comparisons = [(("original", g), ((t, g)), f"{t} − original") for t in TRAINED for g in GAMMAS]
    comparisons += [(((f"offpolicy_s{s}", g)), ((f"onpolicy_s{s}", g)), f"onpolicy_s{s} − offpolicy_s{s}")
                    for s in SEEDS for g in GAMMAS]
    comparisons += [((("offpolicy_s6304", g), ("offpolicy_s6305", g)), (("onpolicy_s6304", g), ("onpolicy_s6305", g)),
                     "on-policy − off-policy (seed means)") for g in GAMMAS]
    comparisons += [(((f"{m}_s6304", g)), ((f"{m}_s6305", g)), f"{m}_s6305 − {m}_s6304 (seed variation)")
                    for m in METHODS for g in GAMMAS]
    comparisons += [(((d, 2)), ((d, 4)), f"{d}: γ=4 − γ=2") for d in DRAFTS]
    rows = []
    for a, b, label in comparisons:
        ga = a[1] if not isinstance(a[0], tuple) else a[0][1]
        gb = b[1] if not isinstance(b[0], tuple) else b[0][1]
        for field in ("tokens_per_s", "accept_per_examined", "latency_s", "target_passes_per_token"):
            pa, pb = prompt_means(a, field), prompt_means(b, field)
            pids = sorted(set(pa) & set(pb))
            if not pids:
                continue
            v = paired_bootstrap([pa[p] for p in pids], [pb[p] for p in pids], n_resamples=resamples)
            rows.append({"comparison": label, "gamma": ga if ga == gb else f"{ga}→{gb}", "field": field,
                         "mean_a": float(np.mean([pa[p] for p in pids])),
                         "mean_b": float(np.mean([pb[p] for p in pids])), "diff": v["diff"],
                         "ci_lo": v["ci95"][0], "ci_hi": v["ci95"][1], "prompts": v["n"],
                         "resamples": v["resamples"], "excludes_0": excludes_zero(v)})
    boot = pd.DataFrame(rows)
    md = boot.assign(diff_ci=[f"{d:+.4f} [{lo:+.4f}, {hi:+.4f}]" for d, lo, hi in zip(boot["diff"], boot.ci_lo,
                                                                                     boot.ci_hi)])
    md = md[md.field.isin(("tokens_per_s", "accept_per_examined"))]
    rep.table(boot, "sp_bootstrap", "Paired bootstrap (over prompts) of throughput and acceptance differences between "
              "drafts", "units/primary_<draft>_g<γ>_r<rep>.jsonl.gz spec rows: tokens_per_s, accept_per_examined, "
              "latency_s, target_passes/new_tokens; common.stats.paired_bootstrap",
              md=md[["comparison", "gamma", "field", "mean_a", "mean_b", "diff_ci", "prompts", "excludes_0"]],
              preface=f"Per-prompt means over the 2 repetitions (same seeds across drafts), b − a, {resamples} "
                      "resamples. tokens_per_s is the per-run rate (output tokens / latency) averaged per prompt. "
                      "Markdown shows tokens_per_s and accept_per_examined; the CSV also has latency_s and "
                      "target_passes_per_token. Trained-vs-original rows reproduce spec_final trained_vs_original.")

    # expected (prefix-bank 1-TV) vs empirical acceptance
    per = read_jsonl(root / "align" / "per_example.jsonl.gz") if (root / "align" / "per_example.jsonl.gz").exists() \
        else []
    exp = defaultdict(list)
    for r in per:
        if r["position"] <= summ.get("cap", 64):
            for d in DRAFTS:
                exp[(r["bank"], r["workload"], d)].append(r["metrics"][d]["accept"])
                exp[(r["bank"], "all", d)].append(r["metrics"][d]["accept"])
    rows = []
    for key, c in summ["conditions"].items():
        d, g = c["draft"], c["gamma"]
        own = f"student_{d}" if d != "original" else "original_draft"
        for w in ("all",) + WORKLOADS:
            emp = c["speculative"] if w == "all" else get(c, "by_workload", w, "speculative")
            if not emp:
                continue
            row = {"draft": d, "gamma": g, "workload": w, "empirical_accept_per_examined": emp["accept_per_examined"],
                   "empirical_examined": emp["examined"]}
            for b, col in [(b, b) for b in SHARED_BANKS] + [(own, "own_rollout_bank")]:
                vals = exp.get((b, w, d), [])
                row[f"expected_{col}"] = float(np.mean(vals)) if vals else np.nan
                row[f"n_{col}"] = len(vals)
            rows.append(row)
    ee = pd.DataFrame(rows)
    rep.table(ee, "sp_expected_vs_empirical", "Expected one-token acceptance (1−TV on bank prefixes, positions ≤ 64) "
              "vs empirical accepted/examined on speculative trajectories",
              "align/per_example.jsonl.gz metrics.<draft>.accept (position ≤ 64); spec_final conditions."
              "<key>.{speculative,by_workload.<w>.speculative}.accept_per_examined",
              md=ee[ee.workload == "all"].drop(columns=[c for c in ee if c.startswith("n_")]),
              preface="Expected values average 1−TV over saved prefixes at positions 1-64 (the benchmark cap), all "
                      "workloads; own_rollout_bank = the draft's own student bank (original_draft for the original). "
                      "CSV adds per-workload rows and prefix counts.")
    if len(ee):
        fig, axes = plt.subplots(1, 3, figsize=(10, 3.3))
        allw = ee[ee.workload == "all"]
        for ax, b in ((axes[0], "exact_spec_original_gamma4"), (axes[1], "target_own")):
            for _, r in allw.iterrows():
                ax.scatter(r[f"expected_{b}"], r.empirical_accept_per_examined, color=COLOR[r.draft],
                           marker=GAMMA_MARKER[r.gamma], s=22)
            n = int(allw[f"n_{b}"].iloc[0])
            ax.set(xlabel=f"expected 1−TV on {BANK_SHORT[b]} bank\n(n={n} prefixes, positions ≤ 64)",
                   ylabel="empirical accepted / examined", title=f"(a) all workloads" if ax is axes[0] else
                   "(b) all workloads, second target-law bank")
        legend_drafts(axes[0], loc="upper left")
        bywl = ee[ee.workload != "all"]
        for _, r in bywl.iterrows():
            axes[2].scatter(r.expected_exact_spec_original_gamma4, r.empirical_accept_per_examined,
                            color=WL_COLOR[r.workload], marker=GAMMA_MARKER[r.gamma], s=16, alpha=0.8)
        axes[2].legend(handles=[plt.Line2D([], [], color=WL_COLOR[w], marker="o", ls="", label=WL_LABEL[w])
                                for w in WORKLOADS] +
                       [plt.Line2D([], [], color="k", marker=GAMMA_MARKER[g], ls="", label=f"γ={g}") for g in GAMMAS],
                       loc="upper left")
        axes[2].set(xlabel="expected 1−TV on exact spec γ=4 bank\n(positions ≤ 64, per workload)",
                    ylabel="empirical accepted / examined",
                    title="(c) by workload (5 drafts × 2 γ each)")
        for ax in axes:
            lims = [min(ax.get_xlim()[0], ax.get_ylim()[0]), max(ax.get_xlim()[1], ax.get_ylim()[1])]
            ax.plot(lims, lims, "k--", lw=0.7)
            ax.set(xlim=lims, ylim=lims)
        rep.figure(fig, "sp_expected_vs_empirical.png", "Expected acceptance on prefix banks vs empirical acceptance "
                   "on speculative trajectories (○ γ=2, □ γ=4)",
                   "align/per_example.jsonl.gz (position ≤ 64); spec_final conditions accept_per_examined")

    # isolated costs, warm-up, fixed-64 diagnostic, baseline stage
    rows = []
    for name, s in summ.get("setups", {}).items():
        for ctx in s["costs"]["per_context"]:
            base = {"setup": name, "context_tokens": ctx["context_tokens"], "target_step_ms": ctx["target_step_ms"]}
            for g in GAMMAS:
                base[f"target_verify_g{g}_ms"] = ctx.get(f"target_verify_g{g}_ms", np.nan)
            for k, v in ctx.items():
                if k.startswith("draft_step_ms|"):
                    rows.append({**base, "draft": k.split("|")[1], "draft_step_ms": v,
                                 "c": v / ctx["target_step_ms"],
                                 **{f"v_g{g}": base[f"target_verify_g{g}_ms"] / ctx["target_step_ms"] for g in GAMMAS}})
    rep.table(pd.DataFrame(rows), "sp_isolated_costs", "Isolated decode costs at several context lengths",
              "spec_final/setup_*.json costs.per_context (median of 10 CUDA-synchronized repeats)")
    rows = []
    for name, s in summ.get("setups", {}).items():
        for k, v in s.get("warmup", {}).items():
            rows.append({"setup": name, "call": k, **{f"{p}_s": v.get(p, np.nan) for p in
                                                     ("total", "prefill", "draft", "verify", "target_forward")}})
    rep.table(pd.DataFrame(rows), "sp_warmup", "Warm-up (cold first call vs second call, 16 tokens; excluded from "
              "benchmark numbers)", "spec_final/setup_*.json warmup.<call>.<timer>")
    rows = []
    for key, c in summ.get("diagnostic_fixed64", {}).items():
        d, g = key.split("|g")
        rows.append({"draft": d, "gamma": int(g), "prompts": c["speedup"]["prompts"],
                     "accept_per_examined": c["speculative"]["accept_per_examined"],
                     "spec_tokens_per_s": c["speculative"]["pooled_tokens_per_s"],
                     "target_tokens_per_s": c["target_only"]["pooled_tokens_per_s"],
                     "speedup": c["speedup"]["speedup"], "ci_lo": c["speedup"]["ci95"][0],
                     "ci_hi": c["speedup"]["ci95"][1]})
    rep.table(pd.DataFrame(rows), "sp_diag_fixed64", "Fixed-64-token throughput diagnostic (24 math prompts × 2 reps, "
              "EOS ignored for timing only)", "spec_final/summary.json diagnostic_fixed64.<draft>|g<γ>")
    base_f = root / "spec_baseline" / "summary.json"
    if base_f.exists():
        base = read_json(base_f)
        bdf = condition_rows(base, load_units(rep, root / "spec_baseline"))
        bdf.insert(0, "stage", "baseline (step 2)")
        fin = df[df.draft == "original"].copy()
        fin.insert(0, "stage", "final (step 6)")
        both = pd.concat([bdf, fin], ignore_index=True)
        rep.table(both, "sp_baseline", "Pretrained-draft baseline (step 2) and its repeat inside the final benchmark",
                  "spec_baseline/summary.json and spec_final/summary.json conditions.original|g<γ>",
                  md=both[["stage", "draft", "gamma", "accept_per_examined", "accept_per_proposed",
                           "mean_accepted_prefix", "target_passes_per_token", "spec_pooled_tokens_per_s",
                           "target_pooled_tokens_per_s", "speedup", "speedup_ci_lo", "speedup_ci_hi",
                           "spec_mean_prefill_s", "spec_decode_tokens_per_s", "target_decode_tokens_per_s"]])
    else:
        rep.note("SP", "spec_baseline/summary.json missing")


def summ_list(summ, which):
    return [c["cost_model"][which]["break_even_alpha"] for c in summ["conditions"].values()]


# ----------------------------------------------------------------------------------------------- T: task / systems


def part_t(rep, root):
    sdir = root / "spec_final"
    summ = read_json(sdir / "summary.json")
    units = load_units(rep, sdir)
    src = "spec_final/summary.json conditions.<draft>|g<γ>"

    # by workload
    rows = []
    for key, c in summ["conditions"].items():
        for w, blk in c["by_workload"].items():
            s, t, sp = blk["speculative"], blk["target_only"], blk["speedup"]
            rows.append({"draft": c["draft"], "gamma": c["gamma"], "workload": w, "prompts": sp["prompts"],
                         "runs": s["runs"], "accept_per_examined": s["accept_per_examined"],
                         "mean_accepted_prefix": s["mean_accepted_prefix"],
                         "target_passes_per_token": s["target_passes_per_token"],
                         "spec_pooled_tokens_per_s": s["pooled_tokens_per_s"],
                         "target_pooled_tokens_per_s": t["pooled_tokens_per_s"],
                         "spec_mean_latency_s": s["mean_latency_s"], "target_mean_latency_s": t["mean_latency_s"],
                         "spec_mean_new_tokens": s["mean_new_tokens"], "target_mean_new_tokens": t["mean_new_tokens"],
                         "spec_eos_rate": s["eos_rate"], "target_eos_rate": t["eos_rate"],
                         "spec_truncation_rate": s["truncation_rate"], "target_truncation_rate": t["truncation_rate"],
                         "speedup": sp["speedup"], "ci_lo": sp["ci95"][0], "ci_hi": sp["ci95"][1]})
    wl = pd.DataFrame(rows)
    md = wl[["draft", "gamma", "workload", "accept_per_examined", "mean_accepted_prefix", "target_passes_per_token",
             "spec_pooled_tokens_per_s", "target_pooled_tokens_per_s", "spec_mean_new_tokens", "spec_eos_rate"]].copy()
    md["speedup [95% CI]"] = [f"{s:.3f} [{lo:.3f}, {hi:.3f}]" for s, lo, hi in zip(wl.speedup, wl.ci_lo, wl.ci_hi)]
    rep.table(wl, "t_by_workload", "Speculative outcomes by workload (math / familiar / held-out extraction)",
              f"{src}.by_workload.<w>.{{speculative,target_only,speedup}}", md=md,
              preface="60 math, 30 familiar and 30 held-out prompts, 2 repetitions each; speedup CI by bootstrap over "
                      "that workload's prompts.")
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.2))
    for ax, field, ylab in ((axes[0], "speedup", "speedup vs adjacent target-only"),
                            (axes[1], "accept_per_examined", "accepted / examined")):
        for i, w in enumerate(WORKLOADS):
            for j, d in enumerate(DRAFTS):
                for g in GAMMAS:
                    r = wl[(wl.workload == w) & (wl.draft == d) & (wl.gamma == g)]
                    if not len(r):
                        continue
                    r = r.iloc[0]
                    xi = i + (j - 2) * 0.14 + (-0.03 if g == 2 else 0.03)
                    yerr = [[r.speedup - r.ci_lo], [r.ci_hi - r.speedup]] if field == "speedup" else None
                    ax.errorbar(xi, r[field], yerr=yerr, fmt=GAMMA_MARKER[g], color=COLOR[d], ms=3.5, capsize=1.5)
        ns = [int(wl[wl.workload == w].prompts.iloc[0]) for w in WORKLOADS]
        ax.set_xticks(range(3), [f"{WL_LABEL[w]}\n({n} prompts × 2)" for w, n in zip(WORKLOADS, ns)])
        ax.set_ylabel(ylab)
    axes[0].axhline(1, color="0.4", lw=0.8, ls=":")
    axes[0].set_title("(a) measured speedup with 95% CI (○ γ=2, □ γ=4)")
    axes[1].set_title("(b) empirical acceptance")
    legend_drafts(axes[1], loc="lower left")
    rep.figure(fig, "t_by_workload.png", "Speedup and acceptance by workload per draft × γ",
               f"{src}.by_workload.<w>.{{speedup,speculative.accept_per_examined}}")

    # by actual output length (each run binned by its own length)
    rows = []
    for (kind, d, g), urows in sorted(units.items()):
        if kind != "primary":
            continue
        for mode in ("spec", "target"):
            for lo, hi in OUT_BINS:
                sel = [r for r in urows if r["mode"] == mode and lo <= r["new_tokens"] <= hi]
                if sel:
                    rows.append({"draft": d, "gamma": g, "mode": mode, "length_bin": f"[{lo},{hi}]",
                                 "math_runs": sum(r["workload"] == "math" for r in sel), **pooled(sel)})
    ln = pd.DataFrame(rows)
    rep.table(ln, "t_by_length", "Outcomes by actual output-length bin (each run binned by its own output length)",
              "units/primary_<draft>_g<γ>_r<rep>.jsonl.gz: new_tokens, latency_s, eos, truncated, target_passes, "
              "accepted, examined, rounds (spec rows match spec_final by_output_length)",
              md=ln[ln["mode"] == "spec"].drop(columns=["mode"]),
              preface="Markdown: speculative runs; CSV also has target-only runs. Bins are unpaired across modes (a "
                      "speculative run and its paired target-only run can land in different bins).")

    # EOS / truncation frequency
    rows = []
    for key, c in summ["conditions"].items():
        for w in ("all",) + WORKLOADS:
            s = c["speculative"] if w == "all" else get(c, "by_workload", w, "speculative")
            t = c["target_only_adjacent"] if w == "all" else get(c, "by_workload", w, "target_only")
            if s:
                rows.append({"draft": c["draft"], "gamma": c["gamma"], "workload": w, "runs": s["runs"],
                             "spec_eos_rate": s["eos_rate"], "spec_truncation_rate": s["truncation_rate"],
                             "target_eos_rate": t["eos_rate"], "target_truncation_rate": t["truncation_rate"],
                             "spec_mean_new_tokens": s["mean_new_tokens"],
                             "target_mean_new_tokens": t["mean_new_tokens"]})
    rep.table(pd.DataFrame(rows), "t_eos_truncation", "EOS and 64-token truncation frequency in the speculative "
              "benchmark", f"{src}.{{speculative,target_only_adjacent}}.{{eos_rate,truncation_rate,mean_new_tokens}}, "
              "by_workload",
              preface="Truncated = hit the 64-token cap without EOS; math outputs are speed-test prefixes, not completed "
                      "solutions (answer quality is t_quality).")

    # standalone quality
    q = read_json(root / "quality" / "summary.json")
    rows = []
    for m in ("target",) + DRAFTS:
        blk = q["models"].get(m)
        if not blk:
            continue
        row = {"model": m}
        for w in WORKLOADS:
            b = blk.get(w, {})
            row[f"{w}_n"] = b.get("n")
            if w == "math":
                row.update(math_accuracy=b.get("accuracy"), math_extractable=b.get("extractable_rate"))
            else:
                row.update({f"{w}_format_compliance": b.get("format_compliance"),
                            f"{w}_contains_answer": b.get("contains_answer"), f"{w}_accuracy": b.get("accuracy")})
            row[f"{w}_truncation_rate"] = b.get("truncation_rate")
            row[f"{w}_mean_new_tokens"] = b.get("mean_new_tokens")
        rows.append(row)
    qd = pd.DataFrame(rows)
    st = q["settings"]
    md = qd[["model", "math_accuracy", "math_extractable", "math_truncation_rate", "familiar_format_compliance",
             "familiar_contains_answer", "familiar_truncation_rate", "heldout_format_compliance",
             "heldout_contains_answer", "heldout_truncation_rate"]]
    rep.table(qd, "t_quality", "Standalone answer quality (sampled, temperature 1)",
              "quality/summary.json models.<model>.{math.{accuracy,extractable_rate},<familiar|heldout>."
              "{format_compliance,contains_answer,accuracy},*.truncation_rate,*.mean_new_tokens,*.n}, settings",
              md=md, preface=f"{st['reps']} sampled repetitions per prompt (n = 120 math, 60 familiar, 60 held-out "
                             f"answers); caps {st['math_cap']} tokens (math, GSM8K numeric answer extraction) and "
                             f"{st['short_cap']} (extraction). Extraction: format_compliance = the cleaned output is only an "
                             "answer of the required type (month / integer / 2-letter code); accuracy = cleaned output "
                             "equals the gold answer exactly; contains_answer = gold answer appears as a whole word "
                             "anywhere in the output. The target row is a reference only.")
    rows = []
    for key, v in q.get("vs_original_bootstrap", {}).items():
        d, w = key.split("|")
        rows.append({"draft": d, "workload": w, "metric": "accuracy (math) / strict-format correct (extraction)",
                     "diff_vs_original": v["diff"], "ci_lo": v["ci95"][0], "ci_hi": v["ci95"][1], "prompts": v["n"],
                     "resamples": v["resamples"], "excludes_0": excludes_zero(v)})
    rep.table(pd.DataFrame(rows), "t_quality_vs_original", "Standalone quality: trained draft − original "
              "(paired bootstrap over prompts)", "quality/summary.json vs_original_bootstrap.<draft>|<workload>")

    # merge error and wrapper overhead
    merges = merge_jobs(root)
    rows = []
    for job, m in merges.items():
        for r, a in m.get("adapters", {}).items():
            for comp in ("merged_vs_unmerged", "reloaded_vs_merged", "adapter_effect_unmerged_vs_base"):
                rows.append({"job": job, "adapter": r, "comparison": comp, "dtype": a["dtype"],
                             "merge_seconds": a["merge_seconds"], "save_seconds": a["save_seconds"], **a[comp]})
    mg = pd.DataFrame(rows)
    rep.table(mg, "t_merge", "Merged vs unmerged logits (FP16 merge into a fresh backbone), two independent jobs",
              "merge/summary.json (job_a) and merge/summary_job_b.json (job_b): adapters.<run>.{merge_seconds,"
              "save_seconds,dtype,merged_vs_unmerged,reloaded_vs_merged,adapter_effect_unmerged_vs_base}",
              md=mg[mg.comparison != "reloaded_vs_merged"],
              preface="Check batch: 4 GSM8K-train + 4 short-form-train prompts, last 16 positions each (128 positions). "
                      "adapter_effect rows give the scale of the change the adapter makes, for reference. "
                      "reloaded_vs_merged (saved and reloaded checkpoint) is in the CSV.")
    rows = []
    for job, m in merges.items():
        w = m.get("wrapper_overhead")
        if not w:
            continue
        iso = w["isolated_step_ms"]
        for label in ("merged", "unmerged_wrapper", "merged_repeat"):
            rows.append({"job": job, "run": w["run"], "gamma": w["gamma"], "prompts": w["prompts"], "path": label,
                         "isolated_draft_step_ms": iso["merged" if label != "unmerged_wrapper" else label],
                         "isolated_target_step_ms": iso["target"], "spec_tokens_per_s": w[label]["tokens_per_s"],
                         "draft_ms_per_pass": w[label]["draft_ms_per_pass"],
                         "accept_per_examined": w[label]["accept_per_examined"],
                         "output_tokens": w[label]["output_tokens"],
                         "draft_ms_ratio_vs_merged": w[label]["draft_ms_per_pass"] / w["merged"]["draft_ms_per_pass"],
                         "tokens_per_s_ratio_vs_merged": w[label]["tokens_per_s"] / w["merged"]["tokens_per_s"]})
    rep.table(pd.DataFrame(rows), "t_wrapper_overhead", "Unmerged PEFT wrapper vs merged checkpoint timing",
              "merge/summary.json and summary_job_b.json wrapper_overhead.{isolated_step_ms,merged,unmerged_wrapper,"
              "merged_repeat}",
              preface="Diagnostic only (not the primary speed comparison): 24 math prompts, γ=4, 64 tokens, same seeds; "
                      "merged_repeat is run after the wrapper to expose drift. Identical accept/examined confirms the "
                      "same sampled trajectories.")

    # amortized training cost
    rows = []
    for key, a in summ.get("amortization", {}).items():
        d, g = key.split("|g")
        sv, ts = a["mean_saving_s_per_request"], a["training_seconds"]
        for base, saving in sv.items():
            for ck, cost in ts.items():
                be = a["break_even_requests"].get(f"{ck}|{base}")
                rows.append({"draft": d, "gamma": int(g), "baseline": base, "training_cost_variant": ck,
                             "training_seconds": cost, "mean_saving_s_per_request": saving,
                             "break_even_requests": be,
                             "status": "slower than baseline: training cost never recovered" if be is None
                             else "recovered after break_even_requests"})
    am = pd.DataFrame(rows)
    if len(am):
        md = am[am.training_cost_variant == "full_pool_per_run"].copy()
        md["break_even_requests"] = md.break_even_requests.map(lambda x: "none" if x is None or not np.isfinite(num(x))
                                                               else f"{x:,.0f}")
        md["mean_saving_ms_per_request"] = md.pop("mean_saving_s_per_request") * 1000
        rep.table(am, "t_amortization", "Amortized training-cost break-even using measured per-request savings",
                  "spec_final/summary.json amortization.<draft>|g<γ>.{training_seconds,mean_saving_s_per_request,"
                  "break_even_requests}",
                  md=md[["draft", "gamma", "baseline", "training_seconds", "mean_saving_ms_per_request",
                         "break_even_requests", "status"]],
                  preface="Saving = mean per-prompt latency of the baseline − of the trained draft's speculative run "
                          "(64-token EOS-aware requests; negative = slowdown). vs_target_only uses the condition's own "
                          "adjacent target-only runs; vs_original_draft uses the original draft's speculative runs at "
                          "the same γ. Training seconds = teacher scoring + student rollout + backward/update + merge "
                          "+ the full teacher pool for off-policy runs (CSV adds the pool shared by the two seeds). "
                          "break-even requests = training seconds / saving per request; none = no positive saving.")

    # representative matched-prompt continuations (standalone samples, same prompt, rep 0)
    texts = {}
    for m in ("target",) + DRAFTS:
        f = root / "quality" / f"{m}.jsonl.gz"
        if f.exists():
            texts[m] = {(r["prompt_id"], r["rep"]): r for r in read_jsonl(f)}
    if "original" in texts:
        lines = ["# Representative matched-prompt continuations (standalone sampled answers)", "",
                 "Same prompt and repetition (rep 0, same sampling seed per batch) across models; outputs truncated to "
                 "400 characters. Selected automatically by the rules stated per example.", ""]
        pids = sorted({p for p, rep_ in texts["original"] if rep_ == 0})

        def ok(m, p, key="correct"):
            r = texts.get(m, {}).get((p, 0))
            return r is not None and bool(r.get(key))

        picks = []
        math_fail = [p for p in pids if p.startswith("GSM8K") and ok("original", p) and
                     not ok("onpolicy_s6304", p) and not ok("onpolicy_s6305", p)]
        if math_fail:
            picks.append(("math: original draft correct, both on-policy students wrong", math_fail[0]))
        fmt_fail = [p for p in pids if "familiar" in p and not ok("offpolicy_s6304", p, "format_compliant") and
                    ok("offpolicy_s6304", p, "contains_answer")]
        if fmt_fail:
            picks.append(("familiar extraction: answer present but strict format violated (offpolicy_s6304)",
                          fmt_fail[0]))
        held = [p for p in pids if "heldout" in p and ok("original", p) and not ok("onpolicy_s6304", p)]
        if held:
            picks.append(("held-out extraction: original correct, onpolicy_s6304 not", held[0]))
        for why, p in picks:
            gold = texts["original"][(p, 0)]["gold"]
            lines += [f"## {p} — {why}", "", f"Gold answer: `{gold}`", "", "| model | correct | format | contains | "
                      "tokens | output (truncated) |", "|---|---|---|---|---|---|"]
            for m in texts:
                r = texts[m].get((p, 0))
                if r is None:
                    continue
                out = r["text"].replace("\n", " ").replace("|", "\\|")[:400]
                lines.append(f"| {m} | {r.get('correct')} | {r.get('format_compliant', '-')} | "
                             f"{r.get('contains_answer', '-')} | {r['new_tokens']}{' (cap)' if r['truncated'] else ''}"
                             f" | {out} |")
            lines.append("")
        rep.text("t_qualitative.md", "\n".join(lines), "Representative matched-prompt continuations illustrating "
                 "observed failures / trade-offs", "quality/<model>.jsonl.gz: prompt_id, rep, text, correct, "
                 "format_compliant, contains_answer, new_tokens, truncated, gold")


# ----------------------------------------------------------------------------------------------- main


def resolve(p):
    p = Path(p)
    return p if p.is_absolute() or p.exists() else ROOT / p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="results/task3", help="Task 3 results directory")
    ap.add_argument("--out", default="report/task3", help="output directory for tables and figures")
    ap.add_argument("--resamples", type=int, default=2000, help="bootstrap resamples (spec: at least 2,000)")
    args = ap.parse_args()
    root, out = resolve(args.root), Path(args.out)
    out = out if out.is_absolute() else ROOT / out
    if not root.is_dir():
        sys.exit(f"--root {root} does not exist")
    rep = Report(out)
    for name, fn, extra in (("S sampler", part_s, ()), ("D distillation", part_d, ()),
                            ("D seed variation", part_d_seeds, ()), ("A alignment", part_a, (args.resamples,)),
                            ("SP speculative", part_sp, (args.resamples,)), ("T task/systems", part_t, ())):
        rep.section(name, fn, rep, root, *extra)
    rep.readme(args.root, args.out)
    if rep.failed:
        print("FAILED sections:", ", ".join(rep.failed))
        sys.exit(1)


if __name__ == "__main__":
    main()
