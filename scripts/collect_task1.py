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
    print(df.round(3).to_string())


if __name__ == "__main__":
    main()
