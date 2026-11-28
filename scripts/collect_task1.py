"""Task 1 tables, paired bootstrap intervals and figures from results/task1 (no GPU needed).

python -m scripts.collect_task1 [--root results/task1]
Writes report/task1/{summary.csv,summary.md,bootstrap.json,*.png}.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common.io import ROOT, read_json, read_jsonl, write_json
from common.stats import paired_bootstrap, paired_ppl_bootstrap

OUT = ROOT / "report" / "task1"
PAIRS = [("p2_s50", "p3_s50"), ("p2_s75", "p3_s75"), ("q2_b4", "q3_int4"), ("q2_b3", "q3_int3"),
         ("q1_b4", "q2_b4"), ("q1_b3", "q2_b3"), ("p1_s50", "p2_s50"), ("p2_s50", "p2x24_s50"),
         ("q2_b4", "q3p_int4"), ("q2_b3", "q3p_int3"), ("q3_int4", "q3p_int4"), ("q3_int3", "q3p_int3")]


def load(root):
    rows = {}
    for d in sorted(Path(root).iterdir()):
        if (d / "summary.json").exists():
            rows[d.name] = read_json(d / "summary.json")
    return rows


def first512(root, cond):
    rows = per_example(root, cond, "hellaswag")[:512]
    return {"hs512_acc": sum(r["acc"] for r in rows) / len(rows),
            "hs512_acc_norm": sum(r["acc_norm"] for r in rows) / len(rows)}


def table(summaries, root):
    out = []
    base = summaries.get("fp16")
    for name, s in summaries.items():
        q, st = s["quality"], s["storage"]
        row = {"condition": name, "wikitext2_ppl": q["wikitext2"]["ppl"], "c4_ppl": q["c4val"]["ppl"],
               "wikitext2_nll": q["wikitext2"]["mean_nll"], "c4_nll": q["c4val"]["mean_nll"],
               "hs_subset": q["hellaswag"]["subset"], "hs_acc": q["hellaswag"]["acc"],
               "hs_acc_norm": q["hellaswag"]["acc_norm"],
               # every condition shares the first 512 examples: the only like-for-like HellaSwag column
               **first512(root, name),
               "eligible_sparsity": st.get("eligible_sparsity", 0.0),
               "nominal_bits": st.get("nominal_bits_per_eligible_weight", 16.0),
               "effective_bits": st.get("effective_bits_per_eligible_weight"),
               "packed_model_MB": st.get("packed_model_bytes", st.get("sparse16_model_bytes", st["dense_fp16_model_bytes"])) / 2**20,
               "sparse16_model_MB": st.get("sparse16_model_bytes", np.nan) / 2**20 if st.get("sparse16_model_bytes") else np.nan,
               "calib_rel_err": s.get("calib_rel_output_error_mean"),
               "compress_s": s["compression_seconds"],
               "prefill512_ms": s["resources"]["prefill_512"]["median_ms"],
               "prefill2048_ms": s["resources"]["prefill_2048"]["median_ms"],
               "decode_ms_tok": s["resources"]["decode_64_after_512"]["ms_per_token"],
               "peak_alloc_MB": s["resources"]["prefill_2048"]["peak_allocated_mb"]}
        out.append(row)
    df = pd.DataFrame(out).set_index("condition")
    if base is not None:
        for col in ("wikitext2_ppl", "c4_ppl"):
            df["d_" + col] = df[col] - df.loc["fp16", col]
    return df


def per_example(root, cond, name):
    return read_jsonl(Path(root) / cond / f"per_example_{name}.jsonl.gz")


def bootstraps(root, summaries):
    res = {}
    for a, b in PAIRS + [("fp16", c) for c in summaries if c != "fp16"]:
        if a not in summaries or b not in summaries:
            continue
        entry = {}
        for suite in ("wikitext2", "c4val"):
            ra, rb = per_example(root, a, suite), per_example(root, b, suite)
            entry[suite + "_ppl"] = paired_ppl_bootstrap([r["nll_sum"] for r in ra], [r["nll_sum"] for r in rb],
                                                         [r["scored_tokens"] for r in ra])
        ha, hb = per_example(root, a, "hellaswag"), per_example(root, b, "hellaswag")
        n = min(len(ha), len(hb))  # shared paired prefix (full 2,000 or the first-512 subset)
        for metric in ("acc", "acc_norm"):
            entry[f"hellaswag_{metric}_first{n}"] = paired_bootstrap([r[metric] for r in ha[:n]],
                                                                    [r[metric] for r in hb[:n]])
        res[f"{b} - {a}"] = entry
    return res


def figures(root, df, summaries):
    OUT.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for prefix, label in (("p1_s", "P1 magnitude"), ("p2_s", "P2 Wanda"), ("p3_s", "P3 nonuniform")):
        sel = df[df.index.str.startswith(prefix)].sort_values("eligible_sparsity")
        for ax, col in zip(axes, ("wikitext2_ppl", "c4_ppl")):
            ax.plot(sel["eligible_sparsity"], sel[col], "o-", label=label)
    for ax, col in zip(axes, ("WikiText-2 PPL", "C4 PPL")):
        ax.set_xlabel("eligible-weight sparsity")
        ax.set_ylabel(col)
        ax.set_yscale("log")
        if "fp16" in df.index:
            ax.axhline(df.loc["fp16", "wikitext2_ppl" if "Wiki" in col else "c4_ppl"], color="k", ls=":", label="FP16")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(OUT / "pruning_quality_vs_sparsity.png", dpi=160)
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for prefix, label in (("q1_", "Q1 uniform"), ("q2_", "Q2 AWQ"), ("q3_", "Q3 mixed (per block)"),
                          ("q3p_", "Q3 mixed (per scaling group)")):
        sel = df[df.index.str.startswith(prefix)].sort_values("packed_model_MB")
        ax.plot(sel["packed_model_MB"], sel["wikitext2_ppl"], "o-", label=label)
    if "fp16" in df.index:
        ax.scatter([df.loc["fp16", "packed_model_MB"]], [df.loc["fp16", "wikitext2_ppl"]], c="k", label="FP16")
    ax.set_xlabel("packed model bytes incl. metadata + FP16 other params (MB)")
    ax.set_ylabel("WikiText-2 PPL")
    ax.set_yscale("log")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "quant_quality_vs_bytes.png", dpi=160)
    sel = df.dropna(subset=["calib_rel_err"])
    fig, ax = plt.subplots(figsize=(5, 3.6))
    ax.scatter(sel["calib_rel_err"], sel["wikitext2_nll"] - df.loc["fp16", "wikitext2_nll"] if "fp16" in df.index else sel["wikitext2_nll"])
    for name, r in sel.iterrows():
        ax.annotate(name, (r["calib_rel_err"], r["wikitext2_nll"] - (df.loc["fp16", "wikitext2_nll"] if "fp16" in df.index else 0)), fontsize=6)
    ax.set_xscale("log")
    ax.set_xlabel("mean relative calibration output error")
    ax.set_ylabel("WikiText-2 ΔNLL vs FP16")
    fig.tight_layout()
    fig.savefig(OUT / "calib_error_vs_heldout.png", dpi=160)
    root = Path(root)
    if (root / "p3_select" / "outlier_ratios.json").exists():
        ratios = read_json(root / "p3_select" / "outlier_ratios.json")
        fig, ax = plt.subplots(figsize=(6, 3.4))
        for m in ratios[0]["ratio"]:
            ax.plot([r["ratio"][m] for r in ratios], label=f"M={m}")
        for t in (50, 75):
            f = root / "p3_select" / f"allocation_s{t}.json"
            if f.exists():
                ax2 = ax.twinx() if t == 50 else ax2
                ax2.plot(read_json(f)["block_sparsity"], "k--" if t == 50 else "k:", label=f"P3 sparsity @{t}%")
                ax2.set_ylabel("allocated block sparsity")
        ax.set_xlabel("block")
        ax.set_ylabel("OWL outlier ratio (Wanda scores > M·mean)")
        ax.legend(loc="upper left", fontsize=7)
        fig.tight_layout()
        fig.savefig(OUT / "p3_sensitivity_allocation.png", dpi=160)
    if (root / "q3_probe" / "sensitivity.json").exists():
        sens = read_json(root / "q3_probe" / "sensitivity.json")["sensitivity"]
        mat = np.array([[r["delta_nll"][b] for b in ("2", "3", "4", "8")] for r in sens]).T
        fig, axes = plt.subplots(2, 1, figsize=(7, 4.2), sharex=True)
        im = axes[0].imshow(np.log10(np.clip(mat, 1e-5, None)), aspect="auto", cmap="viridis")
        axes[0].set_yticks(range(4), ["2", "3", "4", "8"])
        axes[0].set_ylabel("bits")
        fig.colorbar(im, ax=axes[0], label="log10 dev ΔNLL")
        for label in ("int4", "int3"):
            f = root / "q3_probe" / f"allocation_{label}.json"
            if f.exists():
                axes[1].step(range(len(sens)), read_json(f)["block_bits"], where="mid", label=f"{label} budget")
        axes[1].set_xlabel("block")
        axes[1].set_ylabel("assigned bits")
        axes[1].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(OUT / "q3_sensitivity_allocation.png", dpi=160)
    if (root / "q3p_probe" / "sensitivity.json").exists():
        sens = read_json(root / "q3p_probe" / "sensitivity.json")["sensitivity"]
        groups = list(sens[0]["delta_nll"])
        fig, axes = plt.subplots(len(groups) + 1, 1, figsize=(7.5, 7), sharex=True)
        for ax, g in zip(axes, groups):
            mat = np.array([[r["delta_nll"][g][b] for b in ("2", "3", "4", "8")] for r in sens]).T
            im = ax.imshow(np.log10(np.clip(mat, 1e-5, None)), aspect="auto", cmap="viridis", vmin=-5, vmax=1)
            ax.set_yticks(range(4), ["2", "3", "4", "8"])
            ax.set_ylabel(g, fontsize=8)
        fig.colorbar(im, ax=axes[:len(groups)], label="log10 dev ΔNLL")
        for label, style in (("int4", "-"), ("int3", "--")):
            f = root / "q3p_probe" / f"allocation_{label}.json"
            if f.exists():
                ub = read_json(f)["unit_bits"]
                for g in groups:
                    axes[-1].step(range(len(ub)), [u[g] for u in ub], style, where="mid", label=f"{g} ({label})")
        axes[-1].set_xlabel("block")
        axes[-1].set_ylabel("bits")
        axes[-1].legend(fontsize=6, ncol=4)
        fig.savefig(OUT / "q3p_sensitivity_allocation.png", dpi=160, bbox_inches="tight")
    plt.close("all")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "results" / "task1"))
    args = ap.parse_args()
    summaries = load(args.root)
    df = table(summaries, args.root)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "summary.csv")
    (OUT / "summary.md").write_text(df.round(4).to_markdown())
    write_json(OUT / "bootstrap.json", bootstraps(args.root, summaries))
    figures(args.root, df, summaries)
    extras(args.root, summaries)
    print(df.round(3).to_string())




# ------------------------------------------------------------------ extra evidence tables

QUAL_CONFIGS = ["fp16", "p1_s50", "p2_s50", "p3_s50", "p2x24_s50", "q1_b3", "q2_b3", "q3_int3", "q3p_int3"]


def bootstrap_table(boot):
    rows = []
    for pair, metrics in boot.items():
        for metric, v in metrics.items():
            rows.append({"comparison (b - a)": pair, "metric": metric, "diff": v["diff"],
                         "ci95_low": v["ci95"][0], "ci95_high": v["ci95"][1],
                         "n": v.get("n", v.get("windows")), "resamples": v["resamples"],
                         "ci_excludes_0": not (v["ci95"][0] <= 0 <= v["ci95"][1])})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "bootstrap.csv", index=False)
    (OUT / "bootstrap.md").write_text(
        "# Paired 95% bootstrap intervals (2,000 resamples)\n\nPerplexity: whole evaluation windows resampled, "
        "pooled token NLL recomputed, then exponentiated. HellaSwag: examples resampled over the shared paired "
        "subset (first 2000 when both conditions ran the full set, else the first 512).\n\n"
        + df.round(4).to_markdown(index=False))


def budget_table(root, summaries):
    root = Path(root)
    rows = []
    for t in (50, 75):
        f = root / f"p3_s{t}" / "summary.json"
        if f.exists():
            st = read_json(f)["storage"]
            ref = summaries.get(f"p2_s{t}", {}).get("storage", {})
            rows.append({"allocation": f"P3 {t}%", "unit": "eligible zeros", "achieved": st["eligible_zeros"],
                         "target": ref.get("eligible_zeros"), "matched": st["eligible_zeros"] == ref.get("eligible_zeros"),
                         "achieved_sparsity": st["eligible_sparsity"]})
    for probe, label in (("q3_probe", "Q3 per block"), ("q3p_probe", "Q3 per scaling group")):
        for b in ("int4", "int3"):
            f = root / probe / f"allocation_{b}.json"
            if f.exists():
                a = read_json(f)
                rows.append({"allocation": f"{label} @ {b.upper()} budget", "unit": "packed eligible bytes",
                             "achieved": a["eligible_bytes"], "target": a["budget_eligible_bytes"],
                             "matched": a["eligible_bytes"] <= a["budget_eligible_bytes"],
                             "bit_counts": json.dumps(a["counts"])})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "budget_checks.csv", index=False)
    (OUT / "budget_checks.md").write_text(
        "# Matched-budget checks\n\nPruning: P3 must zero exactly as many eligible weights as P1/P2. Quantization: "
        "Q3 packed eligible bytes (codes + FP16 scales + uint8 zero-points) must not exceed the uniform Q2 budget; "
        "non-eligible FP16 parameters are identical across conditions.\n\n" + df.to_markdown(index=False))


def selection_table(root):
    root = Path(root)
    lines = ["# Selection effort (C4 development set only)\n"]
    f = root / "p3_select" / "candidates.json"
    if f.exists():
        c = read_json(f)
        df = pd.DataFrame([{"target": x["target"], "M": x["M"] if x["M"] is not None else "uniform",
                            "lambda": x["lambda"], "dev_ppl": x["dev"]["ppl"],
                            "min_block_sparsity": min(x["block_sparsity"]), "max_block_sparsity": max(x["block_sparsity"])}
                           for x in c["candidates"]])
        df.to_csv(OUT / "p3_candidates.csv", index=False)
        lines += [f"## P3 grid (outlier statistics {c['stats_seconds']:.0f} s; whole search {c['seconds']:.0f} s)\n",
                  "The lowest development NLL per target was selected before any test evaluation.\n",
                  df.round(4).to_markdown(index=False), ""]
    for probe, label in (("q3_probe", "Q3 per block"), ("q3p_probe", "Q3 per scaling group")):
        f = root / probe / "sensitivity.json"
        if f.exists():
            s = read_json(f)
            lines += [f"## {label} sensitivity probe: {s['seconds']:.0f} s, FP16 dev PPL {s['fp16_dev']['ppl']:.3f}\n"]
    (OUT / "selection_effort.md").write_text("\n".join(lines))


def qualitative(root):
    """Fixed, rule-based selection on the shared first-512 HellaSwag subset (no cherry-picking):
    (a) the 3 lowest-order examples FP16 gets right but P2-50% gets wrong; (b) the 3 lowest-order examples FP16 gets
    right but Q2-INT3 gets wrong; (c) the 2 lowest-order examples where FP16 is wrong but some compressed model is right;
    (d) the 2 lowest-order examples every configuration gets right."""
    from common.lm_scoring import hellaswag_docs
    root = Path(root)
    configs = [c for c in QUAL_CONFIGS if (root / c / "per_example_hellaswag.jsonl.gz").exists()]
    rows = {c: per_example(root, c, "hellaswag")[:512] for c in configs}
    docs = hellaswag_docs(512)
    ok = lambda c, i: rows[c][i]["acc_norm"] == 1
    n = 512
    picks = []
    rules = [("FP16 right, P2 50% wrong", lambda i: ok("fp16", i) and not ok("p2_s50", i), 3),
             ("FP16 right, Q2 INT3 wrong", lambda i: ok("fp16", i) and not ok("q2_b3", i), 3),
             ("FP16 wrong, a compressed model right", lambda i: not ok("fp16", i) and any(ok(c, i) for c in configs[1:]), 2),
             ("all configurations right", lambda i: all(ok(c, i) for c in configs), 2)]
    for name, rule, k in rules:
        chosen = [i for i in range(n) if rule(i) and i not in [p for _, p in picks]][:k]
        picks += [(name, i) for i in chosen]
    lines = ["# Qualitative HellaSwag cases\n", qualitative.__doc__.split("\n", 1)[1].strip(), "",
             "Scores are length-normalised log-likelihoods (sum over continuation tokens / characters); "
             "the predicted ending (acc_norm) is marked *, the gold ending is in bold.\n"]
    for name, i in picks:
        d = docs[i]
        lines.append(f"## order {d['order']} — {name}\n\n**Context:** {d['query']}\n")
        header = "| ending | " + " | ".join(configs) + " |"
        lines += [header, "|" + "---|" * (len(configs) + 1)]
        for j, ending in enumerate(d["choices"]):
            text = ending[:70] + ("…" if len(ending) > 70 else "")
            text = f"**{text}**" if j == d["label"] else text
            cells = []
            for c in configs:
                r = rows[c][i]
                score = r["loglik"][j] / len(ending)
                cells.append(f"{score:.3f}{'*' if r['pred_norm'] == j else ''}")
            lines.append(f"| {text} | " + " | ".join(cells) + " |")
        lines.append("")
    (OUT / "qualitative_hellaswag.md").write_text("\n".join(lines))


def write_readme():
    (OUT / "README.md").write_text("""# Task 1 report outputs

Generated by `python -m scripts.collect_task1` from `results/task1/`.

| File | Contents | Source |
|---|---|---|
| summary.csv / summary.md | every condition: WikiText-2 / C4 PPL and NLL, HellaSwag (full or first-512 per spec, plus shared first-512 `hs512_*`), sparsity, nominal/effective bits, packed or sparse-16 bytes, calibration error, compression time, prefill/decode latency, peak memory | `<cond>/summary.json`, `per_example_hellaswag.jsonl.gz` |
| bootstrap.json / bootstrap.csv / bootstrap.md | paired 95% bootstrap CIs (P3-P2, Q3-Q2, Q2-Q1, refined Q3 comparisons, and every condition vs FP16) | `<cond>/per_example_*.jsonl.gz` |
| budget_checks.md | matched sparsity / packed-byte budgets for P3 and both Q3 designs | `p3_s*/summary.json`, `q3*_probe/allocation_*.json` |
| selection_effort.md, p3_candidates.csv | P3 (M, lambda) grid on the dev set; probe run times | `p3_select/candidates.json`, `q3*_probe/sensitivity.json` |
| qualitative_hellaswag.md | rule-selected HellaSwag cases with per-ending scores across configurations | `<cond>/per_example_hellaswag.jsonl.gz`, locked HellaSwag data |
| pruning_quality_vs_sparsity.png | PPL vs eligible sparsity for P1/P2/P3 | summaries |
| quant_quality_vs_bytes.png | PPL vs packed model bytes for Q1/Q2/Q3 | summaries |
| calib_error_vs_heldout.png | calibration output error vs held-out WikiText-2 dNLL | summaries |
| p3_sensitivity_allocation.png | OWL outlier ratio per block and the selected block sparsities | `p3_select/` |
| q3_sensitivity_allocation.png | per-block bit sensitivity heatmap and assigned bits | `q3_probe/` |
| q3p_sensitivity_allocation.png | per-(block, scaling group) bit sensitivity and assigned bits | `q3p_probe/` |
""")


def extras(root, summaries):
    bootstrap_table(read_json(OUT / "bootstrap.json"))
    budget_table(root, summaries)
    selection_table(root)
    qualitative(root)
    write_readme()


if __name__ == "__main__":
    main()
