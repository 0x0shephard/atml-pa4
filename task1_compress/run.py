"""Task 1 runner: one condition per invocation item; every condition starts from the unchanged FP16 checkpoint.

python -m task1_compress.run --probe p3      # OWL statistics + (M, lambda) selection on the 32-seq dev set
python -m task1_compress.run --probe q3      # per-block bit sensitivity on the dev set + budgeted allocation
python -m task1_compress.run fp16 p1_s50 p2_s50 p3_s50 p2x24_s50 q1_b4 q2_b4 q3_int4 ...
"""
from __future__ import annotations

import argparse
import itertools
import time

import numpy as np
import torch

from common.io import RESULTS, read_json, write_json, write_jsonl
from common.lm_scoring import evaluate_quality, load_windows, summarize_ppl, window_nll
from common.models import load_model, load_tokenizer, model_record
from common.runtime import peak_memory, provenance, reset_peak, seed_all, sync, timed
from task1_compress.methods import (integer_allocation, make_prune_block, outlier_ratios, owl_allocation,
                                    quantize_block)
from task1_compress.model_utils import GROUPS, blocks, eligible, parameter_accounting, run_block, sequential, sub
from task1_compress.quant import GROUP, packed_bytes

OUT = RESULTS / "task1"
FULL_HELLASWAG = {"fp16", "p1_s50", "p2_s50", "p3_s50", "q1_b4", "q1_b3", "q2_b4", "q2_b3", "q3_int4", "q3_int3"}
P3_GRID = {"M": (3, 5, 7), "lambda": (0.05, 0.10, 0.15)}
Q3_BITS = (2, 3, 4, 8)
CALIB_BATCH = 8


def calib_tensor(name="c4calib"):
    return torch.tensor([w["token_ids"] for w in load_windows(name)], dtype=torch.long)


def dev_nll(model):
    return summarize_ppl(window_nll(model, load_windows("c4dev"), batch_size=8))


def block_names():
    return [n for names in GROUPS.values() for n in names]


# ------------------------------------------------------------------ resources


@torch.no_grad()
def bench(model, repeats=5):
    dev = next(model.parameters()).device
    g = torch.Generator().manual_seed(6304)
    out = {}
    for length in (512, 2048):
        ids = torch.randint(100, 20000, (1, length), generator=g).to(dev)
        reset_peak()
        out[f"prefill_{length}"] = {**timed(lambda: model(ids, use_cache=False), repeats=repeats), **peak_memory()}
    prompt = torch.randint(100, 20000, (1, 512), generator=g).to(dev)

    def decode():
        o = model(prompt, use_cache=True)
        past, nxt = o.past_key_values, o.logits[:, -1:].argmax(-1)
        sync()
        start = time.perf_counter()
        for _ in range(64):
            o = model(nxt, past_key_values=past, use_cache=True)
            past, nxt = o.past_key_values, o.logits[:, -1:].argmax(-1)
        sync()
        return (time.perf_counter() - start) * 1000

    decode()
    reset_peak()
    times = [decode() for _ in range(repeats)]
    out["decode_64_after_512"] = {"unit": "ms", "repeats": repeats, "times_ms": times,
                                  "median_ms": float(np.median(times)), "ms_per_token": float(np.median(times)) / 64,
                                  **peak_memory()}
    out["execution"] = "dense FP16 PyTorch/SDPA kernels; zeros and fake-quantized weights are not exploited"
    return out


def storage(model, records, kind, bits=None):
    acct = parameter_accounting(model)
    other = acct["fp16_other_bytes"]
    elig = acct["eligible_weights"]
    res = {"accounting": acct, "dense_fp16_model_bytes": acct["fp16_total_bytes"]}
    if kind == "prune":
        zeros = sum(p["zeros"] for r in records for p in r["projections"].values())
        sp = sum(p["sparse_format"]["total_bytes"] for r in records for p in r["projections"].values())
        res.update(eligible_zeros=zeros, eligible_sparsity=zeros / elig, nonzero_fraction=1 - zeros / elig,
                   sparse16_eligible_bytes=sp, sparse16_model_bytes=sp + other,
                   nominal_bits_per_eligible_weight=16.0, dense_fp16_eligible_bytes=acct["fp16_eligible_bytes"])
    elif kind == "quant":
        code = sum(p["packed"]["code_bytes"] for r in records for p in r["projections"].values())
        meta = sum(p["packed"]["meta_bytes"] for r in records for p in r["projections"].values())
        extra = 0  # AWQ inverse scales are folded into norms / up_proj rows: no additional serialized scales
        nominal = sum(p["bits"] * p["packed"]["weights"] for r in records for p in r["projections"].values()) / elig
        res.update(packed_code_bytes=code, packed_meta_bytes=meta, awq_extra_scale_bytes=extra,
                   packed_eligible_bytes=code + meta + extra, packed_model_bytes=code + meta + extra + other,
                   nominal_bits_per_eligible_weight=nominal, effective_bits_per_eligible_weight=8 * (code + meta) / elig)
    return res


# ------------------------------------------------------------------ conditions


def parse(cond):
    if cond == "fp16":
        return {"kind": "none"}
    method, arg = cond.split("_")
    if method in ("p1", "p2", "p3", "p2x24"):
        return {"kind": "prune", "method": {"p1": "magnitude", "p2": "wanda", "p3": "wanda", "p2x24": "wanda24"}[method],
                "sparsity": int(arg[1:]) / 100, "nonuniform": method == "p3"}
    if method in ("q1", "q2"):
        return {"kind": "quant", "awq": method == "q2", "bits": int(arg[1:])}
    if method == "q3":
        return {"kind": "quant", "awq": True, "mixed": arg}
    raise ValueError(cond)


def block_zero_targets(model, sparsity, per_block=None):
    sizes = [sum(sub(b, n).weight.numel() for n in block_names()) for b in blocks(model)]
    total = round(sparsity * sum(sizes))
    fractions = per_block if per_block is not None else [sparsity] * len(sizes)
    return integer_allocation(fractions, sizes, total).tolist()


def run_condition(cond, seqs):
    spec = parse(cond)
    out_dir = OUT / cond
    if (out_dir / "summary.json").exists():
        print("skip", cond, "(done)")
        return
    seed_all()
    print("==", cond, spec, flush=True)
    model, tok = load_model("base"), load_tokenizer("base")
    started = time.time()
    records, extra = [], {}
    if spec["kind"] == "prune":
        per_block = None
        if spec["nonuniform"]:
            alloc = read_json(OUT / "p3_select" / f"allocation_s{int(spec['sparsity'] * 100)}.json")
            per_block, extra["allocation"] = alloc["block_sparsity"], alloc
        targets = block_zero_targets(model, spec["sparsity"], per_block)
        records = sequential(model, seqs, make_prune_block(spec["method"], targets), CALIB_BATCH)
    elif spec["kind"] == "quant":
        if spec.get("mixed"):
            alloc = read_json(OUT / "q3_probe" / f"allocation_{spec['mixed']}.json")
            extra["allocation"] = alloc
            bits_of_block = alloc["block_bits"]
        else:
            bits_of_block = [spec["bits"]] * len(blocks(model))

        def compress(i, block, stats, inputs_kwargs=None):
            return quantize_block(block, stats, {n: bits_of_block[i] for n in block_names()}, spec["awq"],
                                  check=compress.check)
        compress.check = None
        records = sequential_with_check(model, seqs, compress)
    compress_seconds = time.time() - started
    quality = evaluate_quality(model, tok, hellaswag_limit=None if cond in FULL_HELLASWAG else 512)
    resources = bench(model)
    kind = spec["kind"] if spec["kind"] != "none" else None
    summary = {"condition": cond, "spec": spec, "model": model_record("base"),
               "storage": storage(model, records, kind) if kind else storage_fp16(model),
               "compression_seconds": compress_seconds, "calibration": {"set": "c4calib", "sequences": len(seqs),
                                                                       "tokens_per_sequence": seqs.shape[1]},
               "quality": {k: v for k, v in quality.items() if k != "per_example"}, "resources": resources,
               "calib_rel_output_error_mean": mean_error(records), "provenance": provenance(), **extra}
    write_json(out_dir / "blocks.json", records)
    for name, rows in quality["per_example"].items():
        write_jsonl(out_dir / f"per_example_{name}.jsonl.gz", rows)
    write_json(out_dir / "summary.json", summary)
    print(cond, {k: summary["quality"][k] for k in ("wikitext2", "c4val")}, summary["quality"]["hellaswag"]["acc_norm"])
    del model
    import gc
    gc.collect()
    torch.cuda.empty_cache()


def storage_fp16(model):
    acct = parameter_accounting(model)
    return {"accounting": acct, "dense_fp16_model_bytes": acct["fp16_total_bytes"],
            "sparse16_eligible_bytes_if_dense": (acct["eligible_weights"] + 7) // 8 + 2 * acct["eligible_weights"],
            "nominal_bits_per_eligible_weight": 16.0}


def mean_error(records):
    errs = [p["calib_rel_output_error"] for r in records for p in r.get("projections", {}).values()
            if p.get("calib_rel_output_error") is not None]
    return float(np.mean(errs)) if errs else None


@torch.no_grad()
def sequential_with_check(model, seqs, compress):
    """sequential() but hands the block its first calibration batch so AWQ can verify its rescaling."""
    from task1_compress.model_utils import capture_inputs, collect_block_stats
    inputs, kwargs = capture_inputs(model, seqs, CALIB_BATCH)
    records = []
    for i, block in enumerate(blocks(model)):
        stats = collect_block_stats(block, inputs, kwargs, gram=True)
        compress.check = (inputs[0], kwargs, run_block)
        records.append({"block": i, **compress(i, block, stats)})
        del stats
        inputs = [run_block(block, x, kwargs) for x in inputs]
    return records


# ------------------------------------------------------------------ probes (dev set only)


def probe_p3(seqs):
    out = OUT / "p3_select"
    seed_all()
    model = load_model("base")
    t0 = time.time()
    stats_by_block = []

    def keep_stats(i, block, stats):
        stats_by_block.append({g: s for g, s in stats.items()})
        return {}
    sequential(model, seqs, keep_stats, CALIB_BATCH, gram=False)
    ratios = outlier_ratios(model, stats_by_block)
    del stats_by_block
    write_json(out / "outlier_ratios.json", ratios)
    stats_seconds = time.time() - t0
    base_dev = dev_nll(model)
    candidates = []
    for target in (0.50, 0.75):
        uniform = None
        for m, lam in [(None, 0.0)] + list(itertools.product(P3_GRID["M"], P3_GRID["lambda"])):
            fresh = load_model("base")
            alloc = [target] * len(blocks(fresh)) if m is None else \
                owl_allocation([r["ratio"][str(m)] for r in ratios], target, lam).tolist()
            sequential(fresh, seqs, make_prune_block("wanda", block_zero_targets(fresh, target, alloc)),
                       CALIB_BATCH, gram=False, log=None)
            dev = dev_nll(fresh)
            row = {"target": target, "M": m, "lambda": lam, "block_sparsity": alloc, "dev": dev}
            candidates.append(row)
            if m is None:
                uniform = row
            print("P3 candidate", target, m, lam, round(dev["ppl"], 3), flush=True)
            del fresh
            torch.cuda.empty_cache()
        best = min((c for c in candidates if c["target"] == target and c["M"] is not None),
                   key=lambda c: c["dev"]["mean_nll"])
        write_json(out / f"allocation_s{int(target * 100)}.json",
                   {**best, "selection": "min C4-development NLL over the (M, lambda) grid",
                    "uniform_wanda_dev": uniform["dev"], "unit": "transformer block (all 7 projections share s_l)",
                    "bounds": [0.10, 0.85]})
    write_json(out / "candidates.json", {"grid": P3_GRID, "fp16_dev": base_dev, "candidates": candidates,
                                         "stats_seconds": stats_seconds, "seconds": time.time() - t0,
                                         "provenance": provenance()})


def probe_q3(seqs):
    out = OUT / "q3_probe"
    seed_all()
    model = load_model("base")
    t0 = time.time()
    base = dev_nll(model)
    sens = []

    def probe(i, block, stats):
        saved = {k: v.clone() for k, v in block.state_dict().items()}
        row = {"block": i, "delta_nll": {}, "alpha": {}}
        for b in Q3_BITS:
            rec = quantize_block(block, stats, b, awq=True)
            row["delta_nll"][str(b)] = dev_nll(model)["mean_nll"] - base["mean_nll"]
            row["alpha"][str(b)] = rec["alpha"]
            block.load_state_dict(saved)
        print("Q3 probe block", i, {k: round(v, 4) for k, v in row["delta_nll"].items()}, flush=True)
        return row
    sens = sequential(model, seqs, probe, CALIB_BATCH, gram=True)
    shapes = [(sub(blocks(model)[0], n).out_features, sub(blocks(model)[0], n).in_features) for n in block_names()]
    block_bytes = {b: sum(packed_bytes(r, c, b, GROUP)["total_bytes"] for r, c in shapes) for b in Q3_BITS}
    nblocks = len(sens)
    result = {"fp16_dev": base, "sensitivity": sens, "block_bytes": block_bytes, "seconds": time.time() - t0,
              "provenance": provenance()}
    write_json(out / "sensitivity.json", result)
    for label, ref_bits in (("int4", 4), ("int3", 3)):
        budget = nblocks * block_bytes[ref_bits]
        alloc = allocate_bits([r["delta_nll"] for r in sens], block_bytes, budget)
        write_json(out / f"allocation_{label}.json", {**alloc, "budget_eligible_bytes": budget,
                                                      "reference": f"uniform Q2 INT{ref_bits}",
                                                      "objective": "min sum of isolated dev-set delta NLL"})


def allocate_bits(delta, block_bytes, budget):
    """Exact multiple-choice knapsack: blocks have equal shapes, so enumerate how many blocks get each bit width
    (cost depends only on the counts) and solve the assignment of blocks to widths for each feasible count vector."""
    from scipy.optimize import linear_sum_assignment
    bits = sorted(block_bytes)
    n = len(delta)
    cost = np.array([[delta[i][str(b)] for b in bits] for i in range(n)])
    best = None
    for counts in itertools.product(range(n + 1), repeat=len(bits) - 1):
        last = n - sum(counts)
        if last < 0:
            continue
        counts = counts + (last,)
        total = sum(c * block_bytes[b] for c, b in zip(counts, bits))
        if total > budget:
            continue
        columns = [j for j, c in enumerate(counts) for _ in range(c)]
        rows, cols = linear_sum_assignment(cost[:, columns])
        value = cost[rows, np.array(columns)[cols]].sum()
        if best is None or value < best[0]:
            assign = [None] * n
            for r, c in zip(rows, cols):
                assign[r] = bits[columns[c]]
            best = (value, assign, total, counts)
    value, assign, total, counts = best
    return {"block_bits": assign, "predicted_sum_delta_nll": float(value), "eligible_bytes": int(total),
            "counts": dict(zip(map(str, bits), counts))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("conditions", nargs="*")
    ap.add_argument("--probe", choices=["p3", "q3"])
    ap.add_argument("--smoke", action="store_true", help="tiny limits, writes results/task1_smoke (not for reporting)")
    args = ap.parse_args()
    seqs = calib_tensor()
    assert seqs.shape == (128, 512), seqs.shape
    if args.smoke:
        global OUT, P3_GRID
        import common.lm_scoring as scoring
        scoring.SMOKE_LIMIT = 8
        OUT = RESULTS / "task1_smoke"
        P3_GRID = {"M": (5,), "lambda": (0.1,)}
        seqs = seqs[:16]
    if args.probe == "p3":
        probe_p3(seqs)
    elif args.probe == "q3":
        probe_q3(seqs)
    for cond in args.conditions:
        run_condition(cond, seqs)


if __name__ == "__main__":
    main()
