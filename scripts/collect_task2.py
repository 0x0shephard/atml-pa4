"""Task 2 report tables and figures from saved results (no GPU, no model loading).

python -m scripts.collect_task2                                              # results/task2 -> report/task2
python -m scripts.collect_task2 --root results_smoke/task2 --out report_smoke/task2

Reads only the files written by task2_attention/bench_ops.py (A/), task2_attention/train_mqar.py (B/) and
task2_attention/kv/run.py (C/). Missing parts are skipped with a printed note. Every output (PNG at dpi 160, CSV with
full precision, Markdown for the report) is listed in <out>/README.md together with the result fields it came from.
Exit status is 1 if any section raised (the traceback is printed and the remaining sections still run).
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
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

# ---- Part A naming (task2_attention/bench_ops.py)
A_VARIANTS = ("dense", "tiled", "tiled_autograd", "sdpa_default", "sdpa_force_math", "sdpa_force_flash_attention",
              "sdpa_force_efficient_attention", "sdpa_force_cudnn_attention")
A_LABEL = {"dense": "dense (explicit QK^T)", "tiled": "tiled online-softmax (recompute bwd)",
           "tiled_autograd": "tiled (autograd bwd, stores tiles)", "sdpa_default": "SDPA default",
           "sdpa_force_math": "SDPA forced MATH", "sdpa_force_flash_attention": "SDPA forced FLASH",
           "sdpa_force_efficient_attention": "SDPA forced EFFICIENT", "sdpa_force_cudnn_attention": "SDPA forced CUDNN"}
A_COLOR = {v: plt.get_cmap("tab10")(i) for i, v in enumerate(A_VARIANTS)}
A_ERR_FLOOR = 1e-9

# ---- Part B naming (task2_attention/train_mqar.py)
B_CONFIGS = (("dense", 4, "mixed"), ("dense", 8, "mixed"), ("dense", 16, "mixed"), ("dense", 16, "near"),
             ("window", 4, "near"), ("window", 8, "near"), ("window", 16, "near"), ("window", 16, "mixed"),
             ("linear", 4, "mixed"), ("linear", 8, "mixed"), ("linear", 16, "mixed"),
             ("localdil", 4, "mixed"), ("localdil", 16, "mixed"), ("gated", 16, "mixed"))
B_GROUPS = {"B1: dense and window baselines": B_CONFIGS[:8], "B2: linear and local/dilated": B_CONFIGS[8:13],
            "B3: gated linear vs linear comparator": (("linear", 16, "mixed"), ("gated", 16, "mixed"))}
B_COLOR = {c: plt.get_cmap("tab20")(i) for i, c in enumerate(B_CONFIGS)}
SEEDS = (6304, 6305, 6306)
KS, REGIMES = (4, 8, 16), ("near", "far", "mixed")
BINS = ("[0,32)", "[32,64)", "[64,128)", "[128,256)")
B3_PAIR = (("linear", 16, "mixed"), ("gated", 16, "mixed"))

# ---- Part C naming (task2_attention/kv/cache.py POLICIES, kv/run.py PAIRS)
POLICIES = ("fp16_full", "evict_sink_recent", "evict_qaware", "int4_tokenwise", "int4_kivi", "hybrid_qaware_int2")
P_LABEL = {"fp16_full": "FP16 reference", "evict_sink_recent": "Sink+recent (FP16 eviction)",
           "evict_qaware": "Question-aware (FP16 eviction)", "int4_tokenwise": "INT4 token-wise K/V",
           "int4_kivi": "INT4 channel-wise K / token-wise V", "hybrid_qaware_int2": "Hybrid: q-aware FP16 + INT2"}
P_COLOR = {p: plt.get_cmap("tab10")(i) for i, p in enumerate(POLICIES)}
C_PAIRS = (("fp16_full", "evict_sink_recent"), ("fp16_full", "evict_qaware"), ("fp16_full", "int4_tokenwise"),
           ("fp16_full", "int4_kivi"), ("fp16_full", "hybrid_qaware_int2"), ("evict_sink_recent", "evict_qaware"),
           ("int4_tokenwise", "int4_kivi"), ("evict_qaware", "hybrid_qaware_int2"),
           ("int4_kivi", "hybrid_qaware_int2"), ("int4_kivi", "evict_qaware"))
SELECTING = ("evict_sink_recent", "evict_qaware", "hybrid_qaware_int2")
MB = 2 ** 20


# ----------------------------------------------------------------------------------------------- helpers


def num(x):
    """Result value -> float (None, missing and the 'nan'/'inf' strings written by common.io become floats)."""
    if x is None:
        return np.nan
    if isinstance(x, (bool, np.bool_)):
        return float(x)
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


def pm(mean, std, n, digits=3):
    """'mean ± std' (std over seeds; omitted when only one seed is available)."""
    if not np.isfinite(mean):
        return "-"
    return f"{mean:.{digits}f}" if n < 2 or not np.isfinite(std) else f"{mean:.{digits}f} ± {std:.{digits}f}"


def agg(series):
    x = np.asarray([v for v in series if np.isfinite(v)], dtype=float)
    if len(x) == 0:
        return np.nan, np.nan, np.nan, np.nan, 0
    return x.mean(), (x.std(ddof=1) if len(x) > 1 else np.nan), x.min(), x.max(), len(x)


def log2_axis(ax, values):
    ax.set_xscale("log", base=2)
    ax.set_xticks(values)
    ax.set_xticklabels([str(v) for v in values])
    ax.minorticks_off()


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
        path = self.out / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=DPI)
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
        lines = ["# Task 2 report tables and figures", "",
                 f"Generated by `python -m scripts.collect_task2 --root {root} --out {out}` from saved result "
                 "files only (no recomputation of experiments). CSVs keep full precision; Markdown tables are rounded "
                 "for the report. Means ± std are over training seeds (Part B) unless stated otherwise; Part C "
                 "confidence intervals are paired bootstrap over prompts (`common.stats.paired_bootstrap`).", "",
                 "| File | Content | Source result fields |", "|---|---|---|"]
        lines += [f"| `{rel}` | {what} | {src} |" for rel, what, src in self.entries]
        if self.notes:
            lines += ["", "## Notes from this run (skipped or substituted inputs)", ""]
            lines += [f"- {n}" for n in self.notes]
        (self.out / "README.md").write_text("\n".join(lines) + "\n")
        print("wrote", self.out / "README.md")


# ----------------------------------------------------------------------------------------------- Part A


def a_frame(rows):
    out = []
    for r in rows:
        e, parts = r.get("errors", {}), r.get("status_by_part") or {}
        status = r.get("status")
        s_corr = parts.get("correctness", status)
        not_run = "skipped" if status == "skipped" else "not run"
        grad = [num(get(e, g, "max_abs")) for g in ("dq", "dk", "dv")]
        grad_rel = [num(get(e, g, "rel_fro")) for g in ("dq", "dk", "dv")]
        fw, fb = r.get("forward") or {}, r.get("forward_backward") or {}
        msgs = r.get("errors_by_part") or {}
        out.append({
            "dtype": r["dtype"], "L": r["L"], "variant": r["variant"], "forced_backend": r.get("forced_backend"),
            "status": status, "status_correctness": s_corr, "status_forward": parts.get("forward", not_run),
            "status_forward_backward": parts.get("forward_backward", not_run),
            "dispatched": ",".join(get(r, "backend", "dispatched") or []),
            "out_max_abs": num(get(e, "out", "max_abs")), "out_rel_fro": num(get(e, "out", "rel_fro")),
            "grad_max_abs": np.nanmax(grad) if np.isfinite(grad).any() else np.nan,
            "grad_rel_fro": np.nanmax(grad_rel) if np.isfinite(grad_rel).any() else np.nan,
            "dq_max_abs": grad[0], "dk_max_abs": grad[1], "dv_max_abs": grad[2],
            "fwd_median_ms": num(fw.get("median_ms")), "fwd_std_ms": num(fw.get("std_ms")),
            "fwd_bwd_median_ms": num(fb.get("median_ms")), "fwd_bwd_std_ms": num(fb.get("std_ms")),
            "fwd_peak_allocated_mb": num(fw.get("peak_allocated_mb")),
            "fwd_peak_reserved_mb": num(fw.get("peak_reserved_mb")),
            "fwd_bwd_peak_allocated_mb": num(fb.get("peak_allocated_mb")),
            "fwd_bwd_peak_reserved_mb": num(fb.get("peak_reserved_mb")),
            "baseline_allocated_mb": num(fb.get("baseline_allocated_mb", fw.get("baseline_allocated_mb"))),
            "repeats": fw.get("repeats"), "warmup": fw.get("warmup"),
            "reason_or_error": r.get("reason") or "; ".join(f"{k}: {v}" for k, v in msgs.items())})
    return pd.DataFrame(out)


def a_panels(df, ycols, ylabels, titles, floor=None, theory=None):
    """Grid of log-log line plots: rows = ycols, columns = dtypes; one line per variant."""
    dtypes = [d for d in ("float32", "float16") if d in set(df.dtype)]
    Ls = sorted(df.L.unique())
    fig, axes = plt.subplots(len(ycols), len(dtypes), figsize=(3.4 * len(dtypes) + 1.6, 2.5 * len(ycols)),
                             squeeze=False, sharex=True)
    for i, (y, ylab, title) in enumerate(zip(ycols, ylabels, titles)):
        for j, dt in enumerate(dtypes):
            ax = axes[i, j]
            for v in A_VARIANTS:
                d = df[(df.dtype == dt) & (df.variant == v)].sort_values("L")
                d = d[np.isfinite(d[y])]
                if d.empty:
                    continue
                yy = d[y].clip(lower=floor) if floor else d[y]
                ax.plot(d.L, yy, marker="o", ms=3, lw=1.1, color=A_COLOR[v], label=A_LABEL[v],
                        ls="--" if v.startswith("sdpa_force") else "-")
            if theory is not None and i == len(ycols) - 1 or (theory is not None and len(ycols) == 1):
                t = theory[theory.dtype == dt].sort_values("L")
                ax.plot(t.L, t.dense_score_matrix_mb_fp32, "k:", lw=1, label="theory: one B·H·L² FP32 score matrix")
            ax.set_yscale("log")
            log2_axis(ax, Ls)
            ax.set_title(f"{title}, {dt}")
            ax.set_ylabel(ylab)
            if i == len(ycols) - 1:
                ax.set_xlabel("sequence length L (tokens)")
    handles, labels = {}, {}
    for ax in axes.flat:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(lab, h)
    fig.legend(list(handles.values()), list(handles.keys()), loc="outside right center")
    return fig


def a_status_cell(r):
    if r.status == "skipped":
        return "skipped (CPU cap)"
    if r.status_correctness != "ok":
        return r.status_correctness
    if r.status_forward == r.status_forward_backward == "ok":
        return "ok"
    return f"fwd {r.status_forward} / fwd+bwd {r.status_forward_backward}"


def part_a(rep, root):
    adir = root / "A"
    grid = next((g for g in (adir / "grid", adir / "quick" / "grid") if g.is_dir() and any(g.glob("*.json"))), None)
    if grid is None:
        rep.note("A", f"no grid files under {adir}/grid (or quick/grid); Part A skipped")
        return
    if grid.parent.name == "quick":
        rep.note("A", f"using the CPU quick grid {grid}")
    rows, theory = [], []
    for p in sorted(grid.glob("*.json")):
        g = read_json(p)
        rows.extend(g["rows"])
        dt, L = p.stem.split("_L")
        theory.append({"dtype": dt, "L": int(L), **{k: num(v) for k, v in g.get("theory", {}).items()
                                                    if not isinstance(v, str)}})
    df = a_frame(rows).sort_values(["dtype", "L", "variant"])
    theory = pd.DataFrame(theory)
    src = f"{grid.relative_to(root)}/<dtype>_L<L>.json rows[]"
    rep.table(df, "a_grid_long", "Part A: every (dtype, L, variant) — errors, timings, memory, status",
              f"{src}: errors.{{out,dq,dk,dv}}, forward/forward_backward.{{median_ms,std_ms,peak_*_mb,"
              "baseline_allocated_mb}, status, status_by_part, backend.dispatched, errors_by_part, reason")

    fig = a_panels(df, ["out_max_abs", "grad_max_abs"],
                   ["max |O − O_ref|", "max |∇ − ∇_ref| over dQ,dK,dV"],
                   ["Output error", "Gradient error"], floor=A_ERR_FLOOR)
    fig.suptitle(f"Error vs chunked dense FP32 reference (exact 0 drawn at {A_ERR_FLOOR:g})", fontsize=8.5)
    rep.figure(fig, "a_errors_vs_length.png", "Part A: output and gradient max-abs error vs L, by dtype and variant",
               f"{src}: errors.out.max_abs; max of errors.{{dq,dk,dv}}.max_abs")

    fig = a_panels(df, ["fwd_median_ms", "fwd_bwd_median_ms"], ["median latency (ms)", "median latency (ms)"],
                   ["Forward only (no_grad)", "Forward + backward (dQ,dK,dV)"])
    rep.figure(fig, "a_latency_vs_length.png", "Part A: forward and forward+backward median latency vs L (log-log)",
               f"{src}: forward.median_ms, forward_backward.median_ms (CUDA-synchronised, warm-up excluded)")

    fig = a_panels(df, ["fwd_peak_allocated_mb", "fwd_bwd_peak_allocated_mb"],
                   ["peak allocated (MiB)", "peak allocated (MiB)"],
                   ["Forward only", "Forward + backward"], theory=theory)
    fig.suptitle("Peak allocated GPU memory incl. inputs + reference baseline (see a_grid_long baseline_allocated_mb)",
                 fontsize=8)
    rep.figure(fig, "a_memory_vs_length.png", "Part A: peak allocated memory vs L (forward, forward+backward)",
               f"{src}: forward/forward_backward.peak_allocated_mb; theory.dense_score_matrix_mb_fp32")

    # compact backend / unsupported-operation table
    Ls = sorted(df.L.unique())
    comp = []
    for (dt, v), d in df.groupby(["dtype", "variant"], sort=False):
        d = d.set_index("L")
        disp = sorted({x for s in d.dispatched for x in s.split(",") if x})
        errs = sorted({e.split(": ", 1)[-1][:70] for e in d.reason_or_error if e})
        fb = d.forced_backend.iloc[0]
        comp.append({"dtype": dt, "variant": v, "forced backend": fb if isinstance(fb, str) else "-",
                     "dispatched (profiler)": ",".join(disp) or ("n/a (not SDPA)" if not v.startswith("sdpa") else "-"),
                     **{f"L={L}": a_status_cell(d.loc[L]) if L in d.index else "missing" for L in Ls},
                     "note": " | ".join(errs)})
    comp = pd.DataFrame(comp)
    comp["_o"] = comp.variant.map({v: i for i, v in enumerate(A_VARIANTS)})
    comp = comp.sort_values(["dtype", "_o"], ascending=[False, True]).drop(columns="_o")
    rep.table(comp, "a_backend_status", "Part A: SDPA backend dispatch and unsupported/OOM status",
              f"{src}: forced_backend, backend.dispatched, status_by_part.{{correctness,forward,forward_backward}}, "
              "errors_by_part, reason",
              preface="Cell = status per sequence length. 'ok' means correctness, forward-only timing and full "
                      "forward+backward timing all ran; otherwise the two timing parts are listed separately "
                      "('fwd <status> / fwd+bwd <status>'), so forward-only results are never mistaken for full "
                      "forward-backward ones. 'unsupported' = the forced backend raised 'No available kernel' at the "
                      "correctness step, so no timing was attempted. Dispatched backend comes from torch.profiler "
                      "kernel names of one forward+backward.")

    lat = []
    for (dt, v), d in df.groupby(["dtype", "variant"], sort=False):
        d = d.set_index("L")
        cell = lambda r: ("-" if not np.isfinite(r.fwd_median_ms) else f"{r.fwd_median_ms:.3g}") + " / " + (
            "-" if not np.isfinite(r.fwd_bwd_median_ms) else f"{r.fwd_bwd_median_ms:.3g}") + " / " + (
            "-" if not np.isfinite(r.fwd_bwd_peak_allocated_mb) else f"{r.fwd_bwd_peak_allocated_mb:.0f}")
        lat.append({"dtype": dt, "variant": v, **{f"L={L}": cell(d.loc[L]) if L in d.index else "missing"
                                                  for L in Ls}})
    rep.table(pd.DataFrame(lat), "a_latency_memory", "Part A: fwd ms / fwd+bwd ms / fwd+bwd peak allocated MiB",
              f"{src}: forward.median_ms, forward_backward.median_ms, forward_backward.peak_allocated_mb",
              preface="Cell = forward-only median ms / forward+backward median ms / forward+backward peak allocated "
                      "MiB; '-' = not measured (unsupported, OOM or skipped; see a_backend_status).")

    edge = adir / "edge_cases.json" if (adir / "edge_cases.json").exists() else grid.parent / "edge_cases.json"
    if edge.exists():
        e = read_json(edge)
        caus = pd.DataFrame(e.get("causality", []))
        if len(caus):
            rep.table(caus, "a_edge_causality", "Part A: causality check (perturb K/V after t0)",
                      f"{edge.relative_to(root)}: causality[] max_abs_change_rows_le_t0 / _gt_t0")
        ext, msk = [], []
        for r in e.get("extreme_and_masked", []):
            for v, x in r.get("variants", {}).items():
                base = {"case": r["case"], "dtype": r["dtype"], "variant": v}
                if r["case"].startswith("all_masked"):
                    msk.append({**base, **{k: x.get(k) for k in ("status", "masked_rows_all_zero", "masked_rows_nan",
                                                                 "other_rows_finite", "grads_finite",
                                                                 "dq_masked_rows_absmax",
                                                                 "max_abs_vs_dense_other_rows")}})
                else:
                    ext.append({**base, "max_abs_true_score": r.get("max_abs_true_score"),
                                "naive_softmax_finite": r.get("naive_softmax_finite"), "status": x.get("status", "ok"),
                                "out_max_abs": num(get(x, "out", "max_abs")), "out_finite": get(x, "out", "finite"),
                                "grads_finite": x.get("grads_finite")})
        if ext:
            rep.table(pd.DataFrame(ext), "a_edge_extreme_scores", "Part A: extreme-score stability (float64 reference)",
                      f"{edge.relative_to(root)}: extreme_and_masked[case=extreme_*/scores_near_*].variants")
        if msk:
            rep.table(pd.DataFrame(msk), "a_edge_all_masked", "Part A: all-masked rows behaviour",
                      f"{edge.relative_to(root)}: extreme_and_masked[case=all_masked_rows_10_19].variants")
    else:
        rep.note("A", "edge_cases.json missing; causality/extreme/all-masked tables skipped")
    tiles = adir / "tiles.json" if (adir / "tiles.json").exists() else grid.parent / "tiles.json"
    if tiles.exists():
        t = pd.DataFrame([{"dtype": r["dtype"], "L": r["L"], "block_q": r["block_q"], "block_k": r["block_k"],
                           **{f"{g}_max_abs": num(get(r, g, "max_abs")) for g in ("out", "dq", "dk", "dv")}}
                          for r in read_json(tiles)["rows"]])
        rep.table(t, "a_tile_sweep", "Part A: tiled attention error across tile shapes and dtypes",
                  f"{tiles.relative_to(root)}: rows[].{{out,dq,dk,dv}}.max_abs")
    else:
        rep.note("A", "tiles.json missing; tile sweep table skipped")


# ----------------------------------------------------------------------------------------------- Part B


def cfg_name(c):
    return f"{c[0]} K{c[1]} {c[2]}"


def load_runs(rep, bdir):
    runs_dir = next((d for d in (bdir / "runs", bdir / "smoke" / "runs") if d.is_dir() and any(d.glob("*/summary.json"))),
                    None)
    if runs_dir is None:
        return None, {}
    if runs_dir.parent.name == "smoke":
        rep.note("B", f"using smoke runs from {runs_dir} (truncated training, 64 eval sequences per set)")
    runs = {}
    for p in sorted(runs_dir.glob("*/summary.json")):
        s = read_json(p)
        ev = p.parent / "eval_only.json"
        if ev.exists():   # re-evaluation of the saved checkpoint supersedes the end-of-training test numbers
            e = read_json(ev)
            s["test"] = e["test"]
            if "test_testtime_window64" in e:
                s["test_testtime_window64"] = e["test_testtime_window64"]
            rep.note("B", f"{p.parent.name}: test numbers taken from eval_only.json")
        s["_dir"] = p.parent
        runs.setdefault((s["arch"], s["K_train"], s["regime_train"]), {})[s["seed"]] = s
    missing = [f"{cfg_name(c)} s{sd}" for c in B_CONFIGS for sd in SEEDS if sd not in runs.get(c, {})]
    if missing:
        rep.note("B", f"{len(missing)} of {len(B_CONFIGS) * len(SEEDS)} required runs missing: "
                      + ", ".join(missing[:12]) + (" ..." if len(missing) > 12 else ""))
    return runs_dir, runs


def b_test_frame(runs, field="test"):
    out = []
    for c, seeds in runs.items():
        for sd, s in seeds.items():
            for key, v in (s.get(field) or {}).items():
                out.append({"config": cfg_name(c), "arch": c[0], "K_train": c[1], "regime_train": c[2], "seed": sd,
                            "K": v["K"], "regime": v["regime"], "acc": num(v["acc"]), "loss": num(v["loss"]),
                            "sequences": v.get("sequences")})
    return pd.DataFrame(out)


def b_bins_frame(runs, field="test"):
    """Distance-bin accuracy pooled over the three test regimes at each test K (query-count weighted)."""
    out = []
    for c, seeds in runs.items():
        for sd, s in seeds.items():
            pooled = {}
            for v in (s.get(field) or {}).values():
                for b, x in v.get("dist_bins", {}).items():
                    p = pooled.setdefault((v["K"], b), [0.0, 0])
                    p[0] += num(x["acc"]) * x["n"]
                    p[1] += x["n"]
                    out.append({"config": cfg_name(c), "seed": sd, "K": v["K"], "regime": v["regime"], "bin": b,
                                "acc": num(x["acc"]), "n": x["n"]})
            for (k, b), (cor, n) in pooled.items():
                out.append({"config": cfg_name(c), "seed": sd, "K": k, "regime": "pooled", "bin": b,
                            "acc": cor / n if n else np.nan, "n": n})
    return pd.DataFrame(out)


def seq_correct(run, fname, K, regime):
    """Per-sequence accuracy from a per-query file: {sequence id: mean correct over its K queries}."""
    p = run["_dir"] / fname
    if not p.exists():
        return None
    acc = {}
    for r in read_jsonl(p):
        if r["K"] == K and r["regime"] == regime:
            acc.setdefault(r["id"], []).append(float(r["correct"]))
    return {i: float(np.mean(v)) for i, v in acc.items()}


def seq_bootstrap(runs_a, file_a, runs_b, file_b, K, regime, resamples):
    """Paired bootstrap over test sequences of b − a accuracy; per-sequence accuracy averaged over shared seeds."""
    seeds = sorted(set(runs_a) & set(runs_b))
    per_a, per_b = [], []
    for sd in seeds:
        a, b = seq_correct(runs_a[sd], file_a, K, regime), seq_correct(runs_b[sd], file_b, K, regime)
        if a is None or b is None:
            continue
        per_a.append(a)
        per_b.append(b)
    if not per_a:
        return None
    ids = sorted(set.intersection(*[set(x) for x in per_a + per_b]))
    if len(ids) < 2:
        return None
    a = [np.mean([x[i] for x in per_a]) for i in ids]
    b = [np.mean([x[i] for x in per_b]) for i in ids]
    return {**paired_bootstrap(a, b, n_resamples=resamples), "seeds": len(per_a)}


def b_learning_curves(rep, runs, src):
    out = []
    for c, seeds in runs.items():
        key = f"K{c[1]}_{c[2]}"
        for sd, s in seeds.items():
            for pt in s.get("curve_dev", []):
                d = get(pt, "dev", key) or {}
                out.append({"config": cfg_name(c), "seed": sd, "update": pt["update"], "dev_set": key,
                            "dev_acc": num(d.get("acc")), "dev_loss": num(d.get("loss")),
                            "train_seconds": num(pt.get("train_seconds"))})
    df = pd.DataFrame(out)
    if df.empty:
        rep.note("B", "no curve_dev entries; learning curves skipped")
        return
    g = df.groupby(["config", "dev_set", "update"])
    curve = g.agg(n_seeds=("seed", "nunique"), acc_mean=("dev_acc", "mean"), acc_min=("dev_acc", "min"),
                  acc_max=("dev_acc", "max"), loss_mean=("dev_loss", "mean"), loss_min=("dev_loss", "min"),
                  loss_max=("dev_loss", "max")).reset_index()
    rep.table(curve, "b_learning_curves", "Part B: development learning curves (mean, min, max over seeds)",
              f"{src}/<run>/summary.json: curve_dev[].update, curve_dev[].dev['K<K_train>_<regime_train>'].{{acc,loss}}",
              md=curve.round(4))
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 5.2), sharex=True)
    for j, (title, cfgs) in enumerate(B_GROUPS.items()):
        for c in cfgs:
            d = curve[curve.config == cfg_name(c)].sort_values("update")
            if d.empty:
                continue
            for i, m in enumerate(("acc", "loss")):
                ax = axes[i, j]
                ax.plot(d["update"], d[f"{m}_mean"], marker="o", ms=2.5, lw=1.1, color=B_COLOR[c],
                        label=f"{cfg_name(c)} (n={d.n_seeds.max()})")
                ax.fill_between(d["update"], d[f"{m}_min"], d[f"{m}_max"], color=B_COLOR[c], alpha=0.18, lw=0)
        axes[0, j].axhline(1 / 64, color="grey", ls=":", lw=1, label="chance 1/64")
        axes[0, j].set_title(title)
        axes[0, j].set_ylim(-0.02, 1.02)
        axes[0, j].legend(loc="upper left")
        axes[1, j].set_xlabel("optimizer update")
    axes[0, 0].set_ylabel("dev accuracy (training K, regime)")
    axes[1, 0].set_ylabel("dev cross-entropy (nats/query)")
    fig.suptitle("MQAR learning curves on the development set — line = seed mean, band = seed min–max", fontsize=8.5)
    rep.figure(fig, "b_learning_curves.png", "Part B: dev accuracy and loss vs update for every trained mechanism",
               f"{src}/<run>/summary.json: curve_dev")


def b_accuracy(rep, runs, theory, src):
    df = b_test_frame(runs)
    if df.empty:
        rep.note("B", "no test summaries; accuracy tables skipped")
        return df
    g = df.groupby(["config", "arch", "K_train", "regime_train", "K", "regime"])
    t = g.agg(n_seeds=("seed", "nunique"), acc_mean=("acc", "mean"), acc_std=("acc", "std"),
              loss_mean=("loss", "mean"), loss_std=("loss", "std"), sequences=("sequences", "max")).reset_index()
    t["chance_1_over_64"] = 1 / 64
    t["chance_1_over_K"] = 1 / t.K
    reach = (theory or {}).get("_reachable_value_fraction_2layers", {})
    t["reachable_value_fraction_2layers"] = [num(get(reach, a, f"K{k}_{r}")) for a, k, r in zip(t.arch, t.K, t.regime)]
    order = {cfg_name(c): i for i, c in enumerate(B_CONFIGS)}
    t = t.sort_values(["config", "K", "regime"], key=lambda s: s.map(order) if s.name == "config" else s)
    md = t.assign(cell=[pm(m, s, n) for m, s, n in zip(t.acc_mean, t.acc_std, t.n_seeds)]).pivot_table(
        index="config", columns=["K", "regime"], values="cell", aggfunc="first")
    md = md[sorted(md.columns, key=lambda kr: (kr[0], REGIMES.index(kr[1])))]
    md.columns = [f"K{k} {r}" for k, r in md.columns]
    md = md.reindex([n for n in order if n in md.index]).reset_index()
    md.insert(1, "seeds", [int(t[t.config == c].n_seeds.max()) for c in md.config])
    rep.table(t, "b_test_accuracy", "Part B: final-test accuracy by test K and regime (mean ± std over seeds)",
              f"{src}/<run>/summary.json: test['K<K>_<regime>'].{{acc,loss,sequences}}; chance; "
              "theory.json _reachable_value_fraction_2layers", md=md,
              preface="Rows = trained model (arch, training K, training regime); columns = frozen test set. Chance "
                      "baselines: label space 1/64 = 0.0156; random present value 1/K = 0.25 (K=4), 0.125 (K=8), "
                      "0.0625 (K=16). Std is over seeds (omitted if only one seed exists).")

    cfgs = [c for c in B_CONFIGS if cfg_name(c) in set(t.config)]
    ncol = min(5, len(cfgs))
    nrow = int(np.ceil(len(cfgs) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.15 * ncol + 0.3, 1.95 * nrow + 0.3), sharex=True, sharey=True,
                             squeeze=False)
    rc = {"near": "tab:blue", "far": "tab:red", "mixed": "tab:green"}
    for ax, c in zip(axes.flat, cfgs):
        d = t[t.config == cfg_name(c)]
        for r in REGIMES:
            x = d[d.regime == r].sort_values("K")
            ax.errorbar(x.K, x.acc_mean, yerr=x.acc_std.fillna(0), marker="o", ms=3, lw=1, capsize=2,
                        color=rc[r], label=f"{r} test")
        ax.axhline(1 / 64, color="grey", ls=":", lw=1, label="chance 1/64")
        ax.plot(KS, [1 / k for k in KS], color="grey", ls="--", lw=0.8, label="chance 1/K")
        ax.axvline(c[1], color="black", lw=0.6, alpha=0.4)
        ax.set_title(f"{cfg_name(c)} (n={d.n_seeds.max()})")
        log2_axis(ax, KS)
        ax.set_ylim(-0.03, 1.03)
    for ax in axes.flat[len(cfgs):]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("test K (pairs)")
    for ax in axes[:, 0]:
        ax.set_ylabel("test accuracy")
    h, lab = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside lower center", ncol=5)
    fig.suptitle("Final-test accuracy vs number of pairs K (mean ± std over seeds; vertical line = training K)",
                 fontsize=8.5)
    rep.figure(fig, "b_accuracy_by_K.png", "Part B: near/far/mixed test accuracy vs K per trained model",
               f"{src}/<run>/summary.json: test['K<K>_<regime>'].acc")
    return t


def b_distance(rep, runs, src):
    df = b_bins_frame(runs)
    if df.empty:
        rep.note("B", "no dist_bins in test summaries; distance tables skipped")
        return
    g = df.groupby(["config", "K", "regime", "bin"])
    t = g.agg(n_seeds=("seed", "nunique"), acc_mean=("acc", "mean"), acc_std=("acc", "std"),
              queries_per_seed=("n", "mean")).reset_index()
    rep.table(t, "b_distance_bins_long", "Part B: accuracy by source–query distance bin, per test set and pooled",
              f"{src}/<run>/summary.json: test['K<K>_<regime>'].dist_bins[bin].{{acc,n}} "
              "(regime='pooled' = query-weighted pool of near/far/mixed at that K)", md=t.round(4))
    order = [cfg_name(c) for c in B_CONFIGS]
    rows = []
    for c in B_CONFIGS:
        d = t[(t.config == cfg_name(c)) & (t.K == c[1]) & (t.regime == "pooled")].set_index("bin")
        if d.empty:
            continue
        rows.append({"config": cfg_name(c), "test K": c[1],
                     **{b: (pm(d.loc[b].acc_mean, d.loc[b].acc_std, d.loc[b].n_seeds) +
                            f" (n={d.loc[b].queries_per_seed:.0f})" if b in d.index else "-") for b in BINS}})
    rep.table(pd.DataFrame(rows), "b_distance_bins", "Part B: accuracy by distance bin at the training K",
              f"{src}/<run>/summary.json: test[*].dist_bins (pooled over near/far/mixed at K = K_train)",
              preface="Pooled over the near, far and mixed test sets at each model's training K; n = test queries "
                      "per seed in that bin. For W=64 window models no 2-layer path spans more than 2(W−1)=126 "
                      "positions, so [128,256) is outside their receptive field by construction.")

    pooled = t[t.regime == "pooled"]
    cfgs = [c for c in B_CONFIGS if cfg_name(c) in set(pooled.config)]
    hm = pooled[["config", "K", "bin", "n_seeds", "acc_mean", "acc_std", "queries_per_seed"]]
    rep.table(hm, "b_distance_by_load", "Part B: distance × load (test K) accuracy, pooled over regimes",
              f"{src}/<run>/summary.json: test[*].dist_bins pooled over regimes per test K", md=hm.round(4))
    ncol = min(5, len(cfgs))
    nrow = int(np.ceil(len(cfgs) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.2 * ncol + 0.8, 1.75 * nrow + 0.4), squeeze=False)
    im = None
    for ax, c in zip(axes.flat, cfgs):
        d = pooled[pooled.config == cfg_name(c)]
        M = np.full((len(KS), len(BINS)), np.nan)
        for _, r in d.iterrows():
            if r.bin in BINS and r.K in KS:
                M[KS.index(r.K), BINS.index(r.bin)] = r.acc_mean
        im = ax.imshow(M, vmin=0, vmax=1, cmap="viridis", aspect="auto")
        for i in range(len(KS)):
            for j in range(len(BINS)):
                if np.isfinite(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6,
                            color="white" if M[i, j] < 0.6 else "black")
        ax.set_xticks(range(len(BINS)))
        ax.set_xticklabels([b.replace(",", ",\n") for b in BINS], fontsize=5.5)
        ax.set_yticks(range(len(KS)))
        ax.set_yticklabels([f"K={k}*" if k == c[1] else f"K={k}" for k in KS], fontsize=6.5)
        ax.add_patch(plt.Rectangle((-0.5, KS.index(c[1]) - 0.5), len(BINS), 1, fill=False, ec="red", lw=1.2,
                                   clip_on=False))
        ax.set_title(f"{c[0]} — trained K={c[1]} {c[2]} (n={int(d.n_seeds.max())})", fontsize=7)
        ax.grid(False)
    for ax in axes.flat[len(cfgs):]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("source–query distance (tokens)", fontsize=7)
    if im is not None:
        fig.colorbar(im, ax=axes, shrink=0.6, label="test accuracy (seed mean)")
    fig.suptitle("Distance × load: test accuracy by number of pairs K and distance bin, pooled over test regimes "
                 "(red box / * = K the model was trained at)", fontsize=8.5)
    rep.figure(fig, "b_distance_by_load_heatmap.png", "Part B: K × distance-bin accuracy heatmap per trained model",
               f"{src}/<run>/summary.json: test[*].dist_bins")


def b_mask_control(rep, runs, src, resamples):
    dense = {c: s for c, s in runs.items() if c[0] == "dense"
             and any("test_testtime_window64" in x for x in s.values())}
    if not dense:
        rep.note("B", "no dense run with test_testtime_window64; train-vs-test mask control skipped")
        return
    rows, boot = [], []
    for c, seeds in sorted(dense.items(), key=lambda kv: B_CONFIGS.index(kv[0]) if kv[0] in B_CONFIGS else 99):
        comp = ("window", c[1], c[2]) if ("window", c[1], c[2]) in runs else next(
            (w for w in runs if w[0] == "window" and w[1] == c[1]), None)
        for regime in REGIMES:
            key = f"K{c[1]}_{regime}"
            a = [num(get(s, "test", key, "acc")) for s in seeds.values()]
            w64 = [num(get(s, "test_testtime_window64", key, "acc")) for s in seeds.values()]
            wa = [num(get(s, "test", key, "acc")) for s in runs[comp].values()] if comp else []
            ma, sa, _, _, na = agg(a)
            mw, sw, _, _, nw = agg(w64)
            mc, sc, _, _, nc = agg(wa)
            rows.append({"dense model": cfg_name(c), "test set": f"K{c[1]} {regime}",
                         "dense (as trained)": pm(ma, sa, na), "dense + W=64 at test only": pm(mw, sw, nw),
                         "trained window comparator": cfg_name(comp) if comp else "none",
                         "comparator regime matches": bool(comp and comp[2] == c[2]),
                         "trained window acc": pm(mc, sc, nc), "seeds dense/window": f"{na}/{nc}",
                         "_dense": ma, "_w64": mw, "_win": mc})
            if comp:
                r = seq_bootstrap(runs[comp], "test_queries.jsonl.gz", seeds,
                                  "test_queries_testtime_window64.jsonl.gz", c[1], regime, resamples)
                if r:
                    boot.append({"comparison": f"[{cfg_name(c)} + W=64 at test] − [trained {cfg_name(comp)}]",
                                 "test set": f"K{c[1]} {regime}", **r})
    df = pd.DataFrame(rows)
    rep.table(df.drop(columns=["_dense", "_w64", "_win"]), "b_mask_control",
              "Part B: train-time vs test-time W=64 mask (isolation control)",
              f"{src}/<dense run>/summary.json: test, test_testtime_window64; <window run>/summary.json: test",
              preface="'dense + W=64 at test only' = the trained dense weights evaluated with the window-64 mask "
                      "imposed at test time (train_mqar.evaluate(arch='window', impl='mask')). The comparator is the "
                      "separately trained window model at the same training K (same regime when one was trained; "
                      "otherwise flagged). Accuracy mean ± std over seeds.")
    if boot:
        b = pd.DataFrame(boot)
        b[["ci95_lo", "ci95_hi"]] = pd.DataFrame(b.pop("ci95").tolist(), index=b.index)
        rep.table(b, "b_mask_control_bootstrap", "Part B: mask control, paired bootstrap over test sequences",
                  f"{src}/<run>/test_queries.jsonl.gz and test_queries_testtime_window64.jsonl.gz: correct per query",
                  preface="Difference in accuracy (b − a as written); per-sequence accuracy averaged over the seeds "
                          "both models share, then sequences resampled 2,000× with common.stats.paired_bootstrap.")

    bdf = b_bins_frame(runs)
    bdf_w = b_bins_frame(dense, field="test_testtime_window64")
    plots = [c for c in dense if not bdf.empty]
    if not plots:
        return
    fig, axes = plt.subplots(1, len(plots), figsize=(max(4.6, 2.9 * len(plots) + 0.4), 2.8), squeeze=False, sharey=True)
    for ax, c in zip(axes[0], plots):
        comp = ("window", c[1], c[2]) if ("window", c[1], c[2]) in runs else next(
            (w for w in runs if w[0] == "window" and w[1] == c[1]), None)
        series = [("dense (as trained)", bdf, cfg_name(c), "tab:blue"),
                  ("dense + W=64 at test only", bdf_w, cfg_name(c), "tab:orange")]
        if comp:
            series.append((f"trained {cfg_name(comp)}", bdf, cfg_name(comp), "tab:green"))
        for i, (lab, src_df, name, col) in enumerate(series):
            d = src_df[(src_df.config == name) & (src_df.K == c[1]) & (src_df.regime == "pooled")]
            m = d.groupby("bin").acc.mean().reindex(BINS)
            s = d.groupby("bin").acc.std().reindex(BINS).fillna(0)
            x = np.arange(len(BINS)) + (i - 1) * 0.27
            ax.bar(x, m, width=0.27, yerr=s, capsize=1.5, color=col, label=lab)
        ax.set_xticks(range(len(BINS)))
        ax.set_xticklabels(BINS, fontsize=6.5)
        ax.set_title(f"{cfg_name(c)}: test K={c[1]}, regimes pooled")
        ax.set_xlabel("source–query distance (tokens)")
        ax.legend(fontsize=6)
    axes[0, 0].set_ylabel("test accuracy (seed mean ± std)")
    fig.suptitle("W=64 mask in training vs at test only\n(2-layer reach of W=64 is 126 tokens)", fontsize=8)
    rep.figure(fig, "b_mask_control.png", "Part B: dense, dense+W64-at-test and trained window by distance bin",
               f"{src}/<run>/summary.json: test[*].dist_bins, test_testtime_window64[*].dist_bins")


def b_b3(rep, runs, src, resamples):
    lin, gat = (runs.get(c) for c in B3_PAIR)
    if not gat:
        rep.note("B", "no gated (B3) runs; B3 table skipped")
        return
    if not lin:
        rep.note("B", "B3 comparator linear K16 mixed missing; B3 table shows gated only")
    meta = next(iter(gat.values())).get("intervention", {})
    rows = []
    for k in KS:
        for regime in REGIMES:
            key = f"K{k}_{regime}"
            g = {sd: num(get(s, "test", key, "acc")) for sd, s in gat.items()}
            li = {sd: num(get(s, "test", key, "acc")) for sd, s in (lin or {}).items()}
            mg, sg, _, _, ng = agg(g.values())
            ml, sl, _, _, nl = agg(li.values())
            diffs = [g[s] - li[s] for s in g if s in li]
            md_, sd_, _, _, nd = agg(diffs)
            row = {"test set": f"K{k} {regime}", "linear (comparator)": pm(ml, sl, nl), "gated (B3)": pm(mg, sg, ng),
                   "gated − linear (per-seed paired)": pm(md_, sd_, nd), "seeds paired": nd,
                   "bootstrap diff [95% CI] over sequences": "-"}
            if lin and k == 16:
                r = seq_bootstrap(lin, "test_queries.jsonl.gz", gat, "test_queries.jsonl.gz", k, regime, resamples)
                if r:
                    row["bootstrap diff [95% CI] over sequences"] = f"{r['diff']:.3f} [{r['ci95'][0]:.3f}, " \
                                                                    f"{r['ci95'][1]:.3f}] (n={r['n']})"
            rows.append(row)
    pre = (f"Intervention: {meta.get('name')}. Prediction stated before evaluation: \"{meta.get('prediction_stated_before_evaluation')}\". "
           f"Comparator: {meta.get('comparator')}. Extra parameters: {meta.get('extra_params')} "
           f"({100 * num(meta.get('extra_params_fraction')):.2f}% of baseline). Persistent state bytes per layer: "
           f"{meta.get('persistent_state_bytes_per_layer')} (comparator {meta.get('comparator_state_bytes_per_layer')}). "
           f"Selection rule: {meta.get('selection_rule')}. Bootstrap CI (K=16 only, the training load) resamples "
           "test sequences (seed-averaged per-sequence accuracy) with common.stats.paired_bootstrap.")
    rep.table(pd.DataFrame(rows), "b_b3_gated_vs_linear", "Part B3: gated linear attention vs ELU+1 linear comparator",
              f"{src}/gated_K16_mixed_s*/summary.json: intervention, test; linear_K16_mixed_s*/summary.json: test; "
              "test_queries.jsonl.gz", preface=pre)


def b_resources(rep, bdir, runs, theory, src):
    sweep_p = next((p for p in (bdir / "sweep" / "summary.json", bdir / "smoke" / "sweep" / "summary.json")
                    if p.exists()), None)
    sweep = read_json(sweep_p) if sweep_p else None
    if theory is None and sweep is None:
        rep.note("B", "theory.json and sweep/summary.json both missing; resource table skipped")
        return
    if theory is None:
        rep.note("B", "theory.json missing; resource table has measured columns only")
    if sweep is None:
        rep.note("B", "sweep/summary.json missing; resource table has theory columns only")
    archs = ("dense", "window", "localdil", "linear", "gated")
    th = {}
    for a in archs:
        t = (theory or {}).get(a, {})
        far = get(theory or {}, "_reachable_value_fraction_2layers", a, "K16_far")
        tr = [s for c, seeds in runs.items() if c[0] == a for s in seeds.values()]
        th[a] = {"params": get(theory or {}, "_meta", "params", a),
                 "attended pairs / layer (T=256)": t.get("attended_pairs_per_layer") if t.get(
                     "attended_pairs_per_layer") is not None else "n/a (recurrent state)",
                 "max keys / query / head": "/".join(map(str, t["max_keys_per_query_per_head"]))
                 if t.get("max_keys_per_query_per_head") else "all (summarised)",
                 "state bytes / layer": t.get("state_bytes_per_layer"), "state bytes total": t.get("state_bytes_total"),
                 "2-layer max reach (tokens)": t.get("two_layer_max_reachable_distance", "all"),
                 "reachable value frac (K16 far)": num(far),
                 "train updates/s (measured)": agg([num(s.get("updates_per_second")) for s in tr])[0],
                 "train peak alloc MiB (measured)": agg([num(get(s, "train_memory", "peak_allocated_mb"))
                                                         for s in tr])[0]}
    rows = []
    impls = [(r["arch"], r["impl"], r.get("materialises", "")) for r in (sweep or {}).get("rows", [])]
    impls = list(dict.fromkeys(impls)) or [(a, "-", "") for a in archs]
    Ts = sorted({r["T"] for r in (sweep or {}).get("rows", [])})
    for a, impl, note in impls:
        row = {"arch": a, "impl (sweep)": impl, **th.get(a, {})}
        for T in Ts:
            r = next((x for x in sweep["rows"] if x["T"] == T and x["arch"] == a and x["impl"] == impl), None)
            ok = r is not None and r.get("status") == "ok"
            row[f"T={T} ms"] = num(r.get("median_ms")) if ok else (r or {}).get("status", "missing")
            row[f"T={T} peak MiB"] = num(r.get("peak_allocated_mb")) if ok else (r or {}).get("status", "missing")
        row["materialises"] = note
        rows.append(row)
    df = pd.DataFrame(rows)
    pre = ("Theory columns: theory.json at T=256 (pairs summed over 4 heads per layer; state bytes per sequence in FP32 "
           "for the K/V or (S, z) a decoder must keep). Measured: forward-only inference sweep with random embeddings "
           "and random weights" + (f" (batch {sweep.get('batch')}, {sweep.get('repeats')} timed repetitions, median ms, "
                                   f"peak allocated MiB, FP32)" if sweep else "") +
           "; training throughput and peak memory are means over the trained runs of that architecture.")
    rep.table(df, "b_resources", "Part B: theoretical vs measured resource costs",
              f"{bdir.name}/theory.json: <arch>.{{attended_pairs_per_layer,max_keys_per_query_per_head,"
              "state_bytes_per_layer,state_bytes_total,two_layer_max_reachable_distance}, _meta.params, "
              f"_reachable_value_fraction_2layers; {sweep_p.relative_to(bdir.parent) if sweep_p else 'sweep (missing)'}"
              ": rows[].{median_ms,peak_allocated_mb,status,materialises}; runs: updates_per_second, "
              "train_memory.peak_allocated_mb", preface=pre)
    if sweep:
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.0))
        sty = {"dense": "tab:blue", "window": "tab:orange", "localdil": "tab:green", "linear": "tab:red",
               "gated": "tab:purple"}
        ls = ["-", "--", ":", "-."]
        for a, impl, _ in impls:
            d = sorted([r for r in sweep["rows"] if r["arch"] == a and r["impl"] == impl and r.get("status") == "ok"],
                       key=lambda r: r["T"])
            if not d:
                continue
            k = [i for i in impls if i[0] == a].index((a, impl, _))
            for ax, y in zip(axes, ("median_ms", "peak_allocated_mb")):
                ax.plot([r["T"] for r in d], [r[y] for r in d], ls=ls[k % 4], marker="o", ms=3, color=sty.get(a),
                        label=f"{a}/{impl}")
        for ax, lab in zip(axes, ("forward latency, median (ms)", "peak allocated (MiB)")):
            ax.set_yscale("log")
            log2_axis(ax, Ts)
            ax.set_xlabel("sequence length T (tokens)")
            ax.set_ylabel(lab)
        axes[1].legend(loc="best", fontsize=6)
        fig.suptitle(f"Forward-only inference sweep (2-block model, random weights, batch {sweep.get('batch')}, FP32)",
                     fontsize=8.5)
        rep.figure(fig, "b_inference_sweep.png", "Part B: forward-only latency and peak memory vs T per implementation",
                   f"{sweep_p.relative_to(bdir.parent)}: rows[].{{T,arch,impl,median_ms,peak_allocated_mb}}")


def part_b(rep, root, resamples):
    bdir = root / "B"
    if not bdir.is_dir():
        rep.note("B", f"{bdir} missing; Part B skipped")
        return
    theory_p = next((p for p in (bdir / "theory.json", bdir / "smoke" / "theory.json") if p.exists()), None)
    theory = read_json(theory_p) if theory_p else None
    runs_dir, runs = load_runs(rep, bdir)
    if runs_dir is None:
        rep.note("B", f"no runs under {bdir}/runs or {bdir}/smoke/runs; trained-model outputs skipped")
    else:
        src = str(runs_dir.relative_to(root))
        rep.section("B learning curves", b_learning_curves, rep, runs, src)
        rep.section("B accuracy", b_accuracy, rep, runs, theory, src)
        rep.section("B distance", b_distance, rep, runs, src)
        rep.section("B mask control", b_mask_control, rep, runs, src, resamples)
        rep.section("B3", b_b3, rep, runs, src, resamples)
    rep.section("B resources", b_resources, rep, bdir, runs, theory, str(bdir.relative_to(root)))


# ----------------------------------------------------------------------------------------------- Part C


def load_c(rep, cdir):
    for d in (cdir, cdir / "smoke"):
        if (d / "rows.jsonl.gz").exists():
            rows = read_jsonl(d / "rows.jsonl.gz")
        elif any((d / "partial").glob("*.jsonl")):
            rows = {}
            for f in sorted((d / "partial").glob("*.jsonl")):
                for r in read_jsonl(f):
                    if r.get("kind") == "row":
                        rows[(r["id"], r["policy"])] = r
            rows = list(rows.values())
            rep.note("C", f"{d}/rows.jsonl.gz missing; rows read from partial/*.jsonl")
        else:
            continue
        if d.name == "smoke":
            rep.note("C", f"using smoke results from {d}")
        return d, rows
    return None, []


def c_frame(rows):
    df = pd.DataFrame(rows)
    df["peak_alloc_mb"] = [num(get(p, "peak_allocated_mb")) for p in df["peak"]]
    df["prefill_peak_alloc_mb"] = [num(get(p, "peak_allocated_mb")) for p in df["prefill_peak"]]
    df["k_rel_err"] = [num(get(r, "k_rel_err")) for r in df["recon"]]
    df["v_rel_err"] = [num(get(r, "v_rel_err")) for r in df["recon"]]
    df["fp16_frac_positions"] = df["N_fp16"].map(num) / df["L_ctx"]
    for col in ("exact", "ref_exact", "post_prefill_argmax_matches_fp16", "within_budget"):
        df[col] = df[col].astype(bool)
    df["_o"] = df.policy.map({p: i for i, p in enumerate(POLICIES)})
    return df.sort_values(["_o", "id"])


def c_main(rep, df, src):
    lengths = sorted(df.target_tokens.unique())
    out = []
    for pol, d in df.groupby("policy", sort=False):
        cond = d[d.ref_exact]
        sel = pol in SELECTING or pol == "fp16_full"
        row = {"configuration": P_LABEL.get(pol, pol), "policy": pol, "n_prompts": len(d),
               "exact_match": d.exact.mean(), "exact_given_ref_correct": cond.exact.mean() if len(cond) else np.nan,
               "n_ref_correct": len(cond), "ref_nll_sum_mean": d.nll_sum.mean(), "ref_nll_sum_median": d.nll_sum.median(),
               "kl_post_prefill_mean": d.kl_post_prefill_from_fp16.mean(),
               "kl_post_prefill_median": d.kl_post_prefill_from_fp16.median(),
               "kl_teacher_forced_mean": d.kl_teacher_forced_mean_from_fp16.mean(),
               "post_prefill_argmax_match": d.post_prefill_argmax_matches_fp16.mean(),
               "evidence_retained_mean_layers": d.evidence_fp16_retained_mean_layers.map(num).mean() if sel else np.nan,
               "evidence_retained_all_layers": d.evidence_fp16_retained_all_layers.map(num).mean() if sel else np.nan,
               "fp16_positions_frac": d.fp16_frac_positions.mean(),
               **{f"packed_MiB_L{L}": d[d.target_tokens == L].context_bytes.mean() / MB for L in lengths},
               "frac_of_fp16_bytes_mean": d.frac_of_fp16_bytes.mean(), "frac_of_budget_max": d.frac_of_budget.max(),
               "all_within_budget": bool(d.within_budget.all()), "k_rel_err": d.k_rel_err.mean(),
               "v_rel_err": d.v_rel_err.mean(), "all_logits_finite": bool(d.logits_finite.all())}
        out.append(row)
    t = pd.DataFrame(out)
    pct = lambda x: "-" if not np.isfinite(x) else f"{100 * x:.1f}"
    md = pd.DataFrame({
        "Configuration": t.configuration, "n": t.n_prompts, "Exact %": t.exact_match.map(pct),
        "Exact % given ref correct (n)": [f"{pct(a)} ({n})" for a, n in zip(t.exact_given_ref_correct, t.n_ref_correct)],
        "Ref-answer NLL (mean / median)": [f"{a:.3f} / {b:.3f}" for a, b in zip(t.ref_nll_sum_mean,
                                                                                  t.ref_nll_sum_median)],
        "KL post-prefill (mean / median)": [f"{a:.4g} / {b:.4g}" for a, b in zip(t.kl_post_prefill_mean,
                                                                                   t.kl_post_prefill_median)],
        "KL teacher-forced": t.kl_teacher_forced_mean.map(lambda x: f"{x:.4g}"),
        "Evidence retained, mean layers / all layers %": [
            "-" if not np.isfinite(a) else f"{pct(a)} / {pct(b)}"
            for a, b in zip(t.evidence_retained_mean_layers, t.evidence_retained_all_layers)],
        **{f"Packed MiB L≈{L}": t[f"packed_MiB_L{L}"].map(lambda x: f"{x:.2f}") for L in lengths},
        "Frac of FP16 bytes": t.frac_of_fp16_bytes_mean.map(lambda x: f"{x:.3f}"),
        "≤ budget": t.all_within_budget.map({True: "yes", False: "NO"})})
    rep.table(t, "c_main_table", "Part C: matched INT4-budget comparison of the six cache configurations",
              f"{src}: per-prompt rows exact, ref_exact, nll_sum, kl_post_prefill_from_fp16, "
              "kl_teacher_forced_mean_from_fp16, post_prefill_argmax_matches_fp16, evidence_fp16_retained_"
              "{mean_layers,all_layers}, N_fp16, context_bytes, frac_of_fp16_bytes, frac_of_budget, within_budget, recon",
              md=md, preface="Exact = greedy answer's extracted 5-digit code equals the gold code (all prompts kept; the "
                             "conditional column restricts to prompts the FP16 reference got right). NLL = summed "
                             "reference-answer NLL (nats) under teacher forcing. KL = KL(P_fp16 || P_policy) of the "
                             "post-prefill next-token distribution (and mean over teacher-forced positions). Evidence "
                             "retained = fraction of gold evidence tokens kept in FP16 (eviction and the hybrid's FP16 "
                             "selection), averaged over layers / kept in every layer. Packed bytes = serialized "
                             "pre-question context cache incl. metadata, indices and FP16 residual; mean per target "
                             "length. Budget = INT4 channel-wise-K/token-wise-V bytes of the same prompt.")
    parts = []
    for (pol, L), d in df.groupby(["policy", "target_tokens"], sort=False):
        bp = pd.DataFrame(list(d.byte_parts)).fillna(0).mean() / MB
        parts.append({"policy": pol, "target_tokens": L, "n": len(d), "L_ctx_mean": d.L_ctx.mean(),
                      "budget_MiB": d.budget_bytes.mean() / MB, "fp16_context_MiB": d.fp16_context_bytes.mean() / MB,
                      "packed_context_MiB": d.context_bytes.mean() / MB,
                      **{f"part_{k}_MiB": v for k, v in bp.items()},
                      "frac_of_fp16": d.frac_of_fp16_bytes.mean(), "frac_of_budget_max": d.frac_of_budget.max(),
                      "N_fp16_mean": d.N_fp16.map(num).mean(), "fp16_positions_frac": d.fp16_frac_positions.mean(),
                      "decode_component_MiB": d.decode_component_bytes.mean() / MB,
                      "live_bytes_end_MiB": d.live_bytes_end.mean() / MB})
    rep.table(pd.DataFrame(parts).fillna(0), "c_bytes", "Part C: packed-byte accounting by policy and context length",
              f"{src}: context_bytes, byte_parts.*, budget_bytes, fp16_context_bytes, N_fp16, decode_component_bytes, "
              "live_bytes_end")


def c_breakdowns(rep, df, src):
    def summarise(keys):
        out = []
        for k, d in df.groupby(list(keys) + ["policy"], sort=True):
            cond = d[d.ref_exact]
            sel = d.policy.iloc[0] in SELECTING
            out.append({**dict(zip(list(keys) + ["policy"], k)), "n": len(d), "exact": d.exact.mean(),
                        "exact_given_ref_correct": cond.exact.mean() if len(cond) else np.nan,
                        "nll_sum_mean": d.nll_sum.mean(), "kl_post_prefill_mean": d.kl_post_prefill_from_fp16.mean(),
                        "evidence_retained_mean_layers":
                            d.evidence_fp16_retained_mean_layers.map(num).mean() if sel else np.nan})
        t = pd.DataFrame(out)
        t["_o"] = t.policy.map({p: i for i, p in enumerate(POLICIES)})
        return t.sort_values(list(keys) + ["_o"]).drop(columns="_o")

    sources = f"{src}: target_tokens, position, distractors, exact, ref_exact, nll_sum, kl_post_prefill_from_fp16, " \
              "evidence_fp16_retained_mean_layers"
    margins = {}
    for key, title in (("target_tokens", "context length"), ("position", "evidence position"),
                       ("distractors", "distractor count")):
        t = summarise([key])
        margins[key] = t
        rep.table(t, f"c_by_{key}", f"Part C: results by {title}", sources, md=t.round(4))
    cells = summarise(["target_tokens", "position", "distractors"])
    piv = cells.assign(cell=[f"{100 * e:.0f}% ({n})" for e, n in zip(cells.exact, cells.n)]).pivot_table(
        index=["target_tokens", "position", "distractors"], columns="policy", values="cell", aggfunc="first")
    piv = piv[[p for p in POLICIES if p in piv.columns]].rename(columns=P_LABEL).reset_index()
    rep.table(cells, "c_by_cell", "Part C: exact match per grid cell (length × position × distractors)", sources,
              md=piv, preface="Descriptive diagnostics: each cell holds ~10 prompts and is not a separately powered "
                              "comparison. FP16 reference column = full-cache retrieval accuracy per cell (C1).")

    # grouped bars for the three margins
    pos_order = {"start": 0, "middle": 1, "end": 2}
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.7), sharey=True)
    for ax, (key, title) in zip(axes, (("target_tokens", "target context length (tokens)"),
                                       ("position", "evidence position"), ("distractors", "distractor records"))):
        t = margins[key]
        levels = sorted(t[key].unique(), key=lambda v: pos_order.get(v, v))
        pols = [p for p in POLICIES if p in set(t.policy)]
        w = 0.8 / len(pols)
        for i, p in enumerate(pols):
            y = [t[(t[key] == lv) & (t.policy == p)].exact.mean() for lv in levels]
            ax.bar(np.arange(len(levels)) + (i - (len(pols) - 1) / 2) * w, y, width=w, color=P_COLOR[p],
                   label=P_LABEL[p])
        ax.set_xticks(range(len(levels)))
        ax.set_xticklabels([str(lv) for lv in levels])
        ax.set_xlabel(title)
        ax.set_ylim(0, 1.05)
    axes[0].set_ylabel("exact-match accuracy")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside lower center", ncol=3)
    fig.suptitle("Exact-match retrieval by factor (all prompts, matched INT4 budget)", fontsize=8.5)
    rep.figure(fig, "c_breakdown.png", "Part C: exact match by context length, evidence position, distractors",
               f"{src}: exact grouped by target_tokens / position / distractors")

    pols = [p for p in POLICIES if p in set(cells.policy)]
    keys = cells[["target_tokens", "position", "distractors"]].drop_duplicates()
    keys = keys.assign(_p=keys.position.map(pos_order)).sort_values(["target_tokens", "_p", "distractors"])
    M = np.full((len(keys), len(pols)), np.nan)
    for i, (_, k) in enumerate(keys.iterrows()):
        for j, p in enumerate(pols):
            d = cells[(cells.target_tokens == k.target_tokens) & (cells.position == k.position)
                      & (cells.distractors == k.distractors) & (cells.policy == p)]
            if len(d):
                M[i, j] = d.exact.iloc[0]
    fig, ax = plt.subplots(figsize=(5.6, 0.22 * len(keys) + 1.6))
    im = ax.imshow(M, vmin=0, vmax=1, cmap="viridis", aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isfinite(M[i, j]):
                ax.text(j, i, f"{100 * M[i, j]:.0f}", ha="center", va="center", fontsize=6,
                        color="white" if M[i, j] < 0.6 else "black")
    ax.set_xticks(range(len(pols)))
    ax.set_xticklabels([P_LABEL[p] for p in pols], rotation=30, ha="right", fontsize=6.5)
    ax.set_yticks(range(len(keys)))
    ax.set_yticklabels([f"L≈{k.target_tokens} {k.position} d={k.distractors}" for _, k in keys.iterrows()], fontsize=6)
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.7, label="exact match")
    ax.set_title("Exact match (%) per cell (descriptive; ~10 prompts per cell)")
    rep.figure(fig, "c_cells_heatmap.png", "Part C: exact-match heatmap over the 18 grid cells × 6 configurations",
               f"{src}: exact grouped by (target_tokens, position, distractors, policy)")


def c_bootstrap(rep, df, src, resamples):
    lookup = {(r.id, r.policy): r for r in df.itertuples()}
    ids = sorted(df.id.unique())
    out = []
    metrics = ("exact", "exact_given_ref_correct", "nll_sum", "kl_post_prefill_from_fp16",
               "kl_teacher_forced_mean_from_fp16")
    for a, b in C_PAIRS:
        common = [i for i in ids if (i, a) in lookup and (i, b) in lookup]
        for m in metrics:
            if m.startswith("kl") and a == "fp16_full":
                continue   # KL of the reference from itself is 0 by definition: the policy's own KL is the effect
            use = [i for i in common if lookup[(i, "fp16_full")].ref_exact] if m == "exact_given_ref_correct" \
                else common
            col = "exact" if m == "exact_given_ref_correct" else m
            if len(use) < 2:
                continue
            r = paired_bootstrap([float(getattr(lookup[(i, a)], col)) for i in use],
                                 [float(getattr(lookup[(i, b)], col)) for i in use], n_resamples=resamples)
            out.append({"a": a, "b": b, "metric": m, "diff_b_minus_a": r["diff"], "ci95_lo": r["ci95"][0],
                        "ci95_hi": r["ci95"][1], "n_prompts": r["n"], "resamples": r["resamples"],
                        "ci_excludes_0": not (r["ci95"][0] <= 0 <= r["ci95"][1])})
    if not out:
        rep.note("C", "fewer than 2 paired prompts; bootstrap skipped")
        return
    t = pd.DataFrame(out)
    md = t.assign(a=t.a.map(P_LABEL), b=t.b.map(P_LABEL),
                  **{"diff [95% CI]": [f"{d:.4g} [{lo:.4g}, {hi:.4g}]" for d, lo, hi in
                                       zip(t.diff_b_minus_a, t.ci95_lo, t.ci95_hi)]})[
        ["metric", "a", "b", "n_prompts", "diff [95% CI]", "ci_excludes_0"]]
    rep.table(t, "c_bootstrap", "Part C: paired bootstrap 95% CIs for principal method differences",
              f"{src}: per-prompt exact, ref_exact, nll_sum, kl_post_prefill_from_fp16, "
              "kl_teacher_forced_mean_from_fp16; common.stats.paired_bootstrap", md=md,
              preface=f"Difference = mean(b) − mean(a) over prompts, resampling prompts {resamples}× (paired: both "
                      "methods on the same prompts). exact_given_ref_correct restricts to prompts the FP16 reference "
                      "answered correctly. KL pairs against FP16 are omitted because the FP16 KL is 0 by definition.")
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 0.28 * len(C_PAIRS) + 1.2), sharey=True)
    for ax, m, lab in zip(axes, ("exact", "nll_sum"), ("Δ exact-match accuracy (b − a)", "Δ reference NLL, nats (b − a)")):
        d = t[t.metric == m]
        y = np.arange(len(d))[::-1]
        ax.errorbar(d.diff_b_minus_a, y, xerr=[d.diff_b_minus_a - d.ci95_lo, d.ci95_hi - d.diff_b_minus_a],
                    fmt="o", ms=3, capsize=2, color="tab:blue")
        ax.axvline(0, color="black", lw=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels([f"{P_LABEL[b]} − {P_LABEL[a]}" for a, b in zip(d.a, d.b)], fontsize=6)
        ax.set_xlabel(lab)
    fig.suptitle(f"Paired bootstrap 95% CIs over prompts ({resamples} resamples)", fontsize=8.5)
    rep.figure(fig, "c_bootstrap.png", "Part C: forest plot of paired differences (exact match, reference NLL)",
               "c_bootstrap.csv (metric = exact, nll_sum)")


def c_systems(rep, df, src):
    cols = ("prefill_ms", "scoring_ms", "build_ms", "compress_ms", "select_ms", "pack_ms", "unpack_ms",
            "suffix_prefill_ms", "decode_ms", "decode_ms_per_step", "nll_pass_ms")
    out = []
    for (pol, L), d in df.groupby(["policy", "target_tokens"], sort=False):
        row = {"policy": pol, "target_tokens": L, "n": len(d),
               **{f"{c}_mean": d[c].map(num).mean() for c in cols},
               "peak_alloc_MiB_mean": d.peak_alloc_mb.mean(), "peak_alloc_MiB_max": d.peak_alloc_mb.max(),
               "prefill_peak_alloc_MiB_mean": d.prefill_peak_alloc_mb.mean(),
               "model_baseline_alloc_MiB": d.model_baseline_allocated_mb.map(num).mean(),
               "packed_context_MiB": d.context_bytes.mean() / MB, "fp16_context_MiB": d.fp16_context_bytes.mean() / MB,
               "decode_component_MiB": d.decode_component_bytes.mean() / MB,
               "live_cache_end_MiB": d.live_bytes_end.mean() / MB}
        row["peak_alloc_above_baseline_MiB"] = row["peak_alloc_MiB_mean"] - row["model_baseline_alloc_MiB"]
        out.append(row)
    t = pd.DataFrame(out).sort_values(["target_tokens"], kind="stable")
    f = lambda x: "-" if not np.isfinite(x) else f"{x:.1f}"
    md = pd.DataFrame({
        "Configuration": t.policy.map(P_LABEL), "L≈": t.target_tokens, "n": t.n, "Prefill ms": t.prefill_ms_mean.map(f),
        "Scoring ms": t.scoring_ms_mean.map(f), "Compress ms (score+build)": t.compress_ms_mean.map(f),
        "Suffix prefill ms": t.suffix_prefill_ms_mean.map(f), "Decode ms total": t.decode_ms_mean.map(f),
        "Decode ms/step": t.decode_ms_per_step_mean.map(f), "Peak alloc MiB": t.peak_alloc_MiB_mean.map(f),
        "Prefill peak MiB": t.prefill_peak_alloc_MiB_mean.map(f),
        "Packed ctx MiB (calc.)": t.packed_context_MiB.map(lambda x: f"{x:.2f}"),
        "Live cache at end MiB (calc.)": t.live_cache_end_MiB.map(lambda x: f"{x:.2f}"),
        "FP16 ctx MiB": t.fp16_context_MiB.map(lambda x: f"{x:.2f}")})
    rep.table(t, "c_systems", "Part C: systems costs per configuration and context length",
              f"{src}: prefill_ms, scoring_ms, build_ms, compress_ms, select_ms, pack_ms, unpack_ms, suffix_prefill_ms, "
              "decode_ms, decode_ms_per_step, nll_pass_ms, peak.peak_allocated_mb, prefill_peak.peak_allocated_mb, "
              "model_baseline_allocated_mb, context_bytes, fp16_context_bytes, decode_component_bytes, live_bytes_end",
              md=md, preface="Means over prompts. Prefill is the shared full-FP16 context prefill (identical for every "
                             "configuration: eviction after prefill does not reduce prefill peak memory). Peak "
                             "allocated = torch peak during build + generation + teacher-forced pass, including the "
                             "model weights (baseline column in the CSV). 'calc.' = serialized/packed bytes; quantized "
                             "caches are dequantized to FP16 before SDPA, so allocated memory does not shrink with them.")
    pols = [p for p in POLICIES if p in set(t.policy)]
    Ls = sorted(t.target_tokens.unique())
    fig, axes = plt.subplots(1, len(Ls), figsize=(4.4 * len(Ls), 2.8), squeeze=False)
    for ax, L in zip(axes[0], Ls):
        d = t[t.target_tokens == L].set_index("policy").reindex(pols)
        x = np.arange(len(pols))
        ax.bar(x - 0.2, d.packed_context_MiB, 0.4, color="tab:blue", label="packed context cache (calculated)")
        ax.bar(x + 0.2, d.peak_alloc_above_baseline_MiB, 0.4, color="tab:orange",
               label="peak allocated − model baseline (measured)")
        ax.set_xticks(x)
        ax.set_xticklabels([P_LABEL[p] for p in pols], rotation=30, ha="right", fontsize=6)
        ax.set_ylabel("MiB")
        ax.set_title(f"target context ≈ {L} tokens")
    axes[0, 0].legend(fontsize=6)
    fig.suptitle("Calculated packed cache size vs measured allocated GPU memory", fontsize=8.5)
    rep.figure(fig, "c_packed_vs_allocated.png", "Part C: calculated packed bytes vs measured peak allocated memory",
               f"{src}: context_bytes, peak.peak_allocated_mb − model_baseline_allocated_mb")


def c_packing(rep, cdir, root):
    p = cdir / "packing_bench.json"
    if not p.exists():
        rep.note("C", f"{p} missing; packed encode/decode benchmark table skipped")
        return
    pb = read_json(p)
    out = []
    for r in pb["rows"]:
        fp16 = r.get("decode_step_fp16_same_shape") or r.get("decode_step") or {}
        step = r.get("decode_step_with_unpack") or {}
        out.append({"B": r["B"], "L": r["L"], "layout": r["layout"], "bits": r.get("bits", 16),
                    "pack_ms": num(get(r, "pack", "median_ms")), "unpack_dequant_ms": num(get(r, "unpack_dequant",
                                                                                               "median_ms")),
                    "decode_step_with_unpack_ms": num(step.get("median_ms")),
                    "decode_step_fp16_ms": num(fp16.get("median_ms")),
                    "decode_overhead_ms": num(step.get("median_ms")) - num(fp16.get("median_ms")),
                    "serialized_MiB": num(r.get("serialized_bytes")) / MB,
                    "formula_MiB": num(r.get("formula_bytes")) / MB,
                    "bytes_match_formula": r.get("serialized_bytes") == r.get("formula_bytes") if "formula_bytes" in r
                    else None, "peak_alloc_MiB": num(get(r, "peak", "peak_allocated_mb"))})
    t = pd.DataFrame(out).sort_values(["B", "L"], kind="stable")
    Ls = sorted(int(x) for x in t.L.unique())
    pre = (f"Random standard-normal FP16 K/V, {pb.get('repeats')} timed repetitions after {pb.get('warmup')} warm-up "
           f"(median ms, CUDA-synchronised). {pb.get('decode_step', '')}")
    if max(Ls) < 2048:
        rep.note("C", f"packing benchmark lengths {Ls} are the quick/smoke lengths, not 2,048/4,096")
    rep.table(t, "c_packing_bench", "Part C: packed-cache encode/decode benchmark (batch 1 and 8)",
              f"{p.relative_to(root)}: rows[].{{B,L,layout,pack,unpack_dequant,decode_step_with_unpack,"
              "decode_step_fp16_same_shape,decode_step,serialized_bytes,formula_bytes,peak}", md=t.round(3),
              preface=pre)


def c_c1(rep, cdir, root):
    p = cdir / "c1.jsonl.gz"
    if not p.exists():
        rep.note("C", "c1.jsonl.gz missing; C1 validation table skipped")
        return
    c1 = read_jsonl(p)
    if not c1:
        rep.note("C", "c1.jsonl.gz empty; C1 validation table skipped")
        return
    d = pd.DataFrame(c1)
    t = pd.DataFrame([{
        "prompts": len(d), "split vs full: max |Δlogit| (max over prompts)": d.split_vs_full_max_abs_logit_diff.max(),
        "split vs full: median of max |Δlogit|": d.split_vs_full_max_abs_logit_diff.median(),
        "split vs full: argmax agreement (mean)": d.split_vs_full_argmax_agree.mean(),
        "within tolerance rate": d.split_vs_full_within_tol.mean(), "tolerance": d.tolerance.iloc[0],
        "HF generate() match rate": d.hf_generate_match.mean(), "keep-100% eviction path match rate":
            d.keep_all_match.mean(), "keep-100% post-prefill max |Δlogit|":
            d.keep_all_post_prefill_max_abs_logit_diff.max(),
        "keep-100% |ΔNLL| max": d.keep_all_nll_diff.abs().max(),
        "all reference logits finite": bool(d.reference_logits_finite.all())}])
    rep.table(t, "c_c1_validation", "Part C1: full-precision cache reference validation",
              f"{p.relative_to(root)}: split_vs_full_*, hf_generate_match, keep_all_*, reference_logits_finite",
              md=t.T.reset_index().rename(columns={"index": "check", 0: "value"}))


def c_qualitative(rep, cdir, root):
    qdir = cdir / "qualitative"
    files = sorted(qdir.glob("*.jsonl.gz")) if qdir.is_dir() else []
    if not files:
        rep.note("C", "no qualitative/*.jsonl.gz; aligned generations and selection masks skipped")
        return
    lines = ["# Part C: fixed qualitative set — aligned generations, evidence spans and FP16 selections", "",
             "Fixed set = every case id ending in -00. Generations are the raw greedy outputs (special tokens "
             "removed). 'FP16 kept' = positions stored in FP16 (eviction: all others dropped; hybrid: all others "
             "INT2). Evidence coverage = fraction of gold evidence token positions in the FP16 set, mean over layers.", ""]
    for f in files:
        q = read_jsonl(f)[0]
        ev = np.asarray(q["evidence_tokens"])
        L = q["L_ctx"]
        lines += [f"## {q['id']} (L_ctx = {L}, evidence tokens {ev.min()}–{ev.max()})", "",
                  f"Evidence: `{q['evidence_text'].strip()}`", "",
                  f"Question: `{q['question_text'].strip().splitlines()[1] if len(q['question_text'].strip().splitlines()) > 1 else q['question_text'].strip()}`",
                  "", "| Configuration | Generation | FP16 kept / layer | Evidence coverage |", "|---|---|---|---|"]
        masks = {}
        for pol in POLICIES:
            if pol not in q["generations"]:
                continue
            sel = q["selections"].get(pol)
            kept, cov = "all", "1.00"
            if sel:
                layers = sel * (len(q["selections"].get("evict_qaware") or [None]) if len(sel) == 1 else 1)
                m = np.zeros((len(layers), L), dtype=bool)
                for i, s in enumerate(layers):
                    m[i, [x for x in s if x < L]] = True
                masks[pol] = m
                kept = f"{m.sum(1).mean():.0f} ({100 * m.mean():.1f}%)" + (" shared" if len(sel) == 1 else "")
                cov = f"{m[:, ev[ev < L]].mean():.2f}"
            elif pol.startswith("int4"):
                kept, cov = "none (all INT4)", "1.00 (all INT4)"
            gen = q["generations"][pol].replace("|", "\\|").replace("\n", " ")
            lines.append(f"| {P_LABEL[pol]} | `{gen}` | {kept} | {cov} |")
        lines.append("")
        if masks:
            fig, axes = plt.subplots(len(masks), 1, figsize=(7, 1.1 * len(masks) + 0.6), squeeze=False, sharex=True)
            for ax, (pol, m) in zip(axes[:, 0], masks.items()):
                ax.imshow(m, aspect="auto", cmap="Greys", interpolation="nearest", vmin=0, vmax=1)
                ax.axvspan(ev.min() - 0.5, ev.max() + 0.5, color="red", alpha=0.35, lw=0)
                ax.set_ylabel("layer", fontsize=6.5)
                ax.set_title(f"{P_LABEL[pol]}: FP16-kept positions (black); gold evidence span (red)", fontsize=7)
                ax.grid(False)
            axes[-1, 0].set_xlabel("context token position")
            rel = f"c_qualitative/{q['id']}_selection_masks.png"
            rep.figure(fig, rel, f"Part C: FP16 token-selection masks per layer for {q['id']}",
                       f"{f.relative_to(root)}: selections, evidence_tokens")
            lines += [f"![selection masks]({rel})", ""]
    rep.text("c_qualitative.md", "\n".join(lines), "Part C: aligned generations, evidence spans, FP16 selections",
             f"{qdir.relative_to(root)}/<id>.jsonl.gz: generations, evidence_text, evidence_tokens, question_text, "
             "selections")


def part_c(rep, root, resamples):
    cdir, rows = load_c(rep, root / "C")
    if cdir is None:
        rep.note("C", f"no rows.jsonl.gz or partial/*.jsonl under {root / 'C'} (or C/smoke); Part C skipped")
        return
    src = f"{(cdir / 'rows.jsonl.gz').relative_to(root)}"
    if rows:
        df = c_frame(rows)
        missing = [p for p in POLICIES if p not in set(df.policy)]
        if missing:
            rep.note("C", f"policies missing from rows: {missing}")
        n = df.id.nunique()
        if n < 180:
            rep.note("C", f"only {n} of 180 prompts present")
        rep.section("C main", c_main, rep, df, src)
        rep.section("C breakdowns", c_breakdowns, rep, df, src)
        rep.section("C bootstrap", c_bootstrap, rep, df, src, resamples)
        rep.section("C systems", c_systems, rep, df, src)
    rep.section("C packing", c_packing, rep, cdir, root)
    rep.section("C1", c_c1, rep, cdir, root)
    rep.section("C qualitative", c_qualitative, rep, cdir, root)


# ----------------------------------------------------------------------------------------------- main


def resolve(p):
    p = Path(p)
    return p if p.is_absolute() or p.exists() else ROOT / p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="results/task2", help="Task 2 results directory (contains A/, B/, C/)")
    ap.add_argument("--out", default="report/task2", help="output directory for tables and figures")
    ap.add_argument("--resamples", type=int, default=2000, help="bootstrap resamples (spec: at least 2,000)")
    args = ap.parse_args()
    root, out = resolve(args.root), Path(args.out)
    out = out if out.is_absolute() else ROOT / out
    if not root.is_dir():
        sys.exit(f"--root {root} does not exist")
    rep = Report(out)
    rep.section("A", part_a, rep, root)
    rep.section("B", part_b, rep, root, args.resamples)
    rep.section("C", part_c, rep, root, args.resamples)
    rep.readme(args.root, args.out)
    if rep.failed:
        print("FAILED sections:", ", ".join(rep.failed))
        sys.exit(1)


if __name__ == "__main__":
    main()
