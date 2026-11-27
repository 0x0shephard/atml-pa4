"""Task 2A benchmark: dense vs tiled online-softmax vs PyTorch SDPA on identical synthetic Q, K, V.

python -m task2_attention.bench_ops            # full grid, B=2 H=4 d=64, L in 256..8192, FP32 + FP16
python -m task2_attention.bench_ops --quick    # CPU smoke: L in {256, 512}, 2 timing repetitions

Writes results/task2/A/
  grid/<dtype>_L<L>.json   one file per (dtype, L): every variant's errors, timings, memory, backend (resumable)
  tiles.json               tile-size sweep (exactness across tile shapes and dtypes)
  edge_cases.json          causality perturbation, extreme scores (incl. near the FP16 max), all-masked rows
  summary.json + rows.jsonl.gz   aggregated table and provenance

Error reference: dense attention in FP32 evaluated in query-row chunks (`ops.reference_attention`), with the same
FP32 Q/K/V the FP16 tensors were rounded from, and the same random output gradient. Timing: `common.runtime.timed`
(CUDA-synchronised), 3 warm-up + 10 timed repetitions for forward (no_grad) and for forward+backward
(torch.autograd.grad w.r.t. Q, K, V). Memory: peak allocated/reserved after torch.cuda.reset_peak_memory_stats, with
the baseline allocation (inputs + reference) recorded so the increment can be computed.
"""
from __future__ import annotations

import argparse
import math
import time
import traceback

import torch

from common.io import RESULTS, read_json, write_json, write_jsonl
from common.runtime import device, peak_memory, provenance, reset_peak, seed_all, timed
from task2_attention import ops

OUT = RESULTS / "task2" / "A"
B, H, D = 2, 4, 64
LENGTHS = (256, 512, 1024, 2048, 4096, 8192)
DTYPES = {"float32": torch.float32, "float16": torch.float16}
TILE = (128, 128)
SDPA_BACKENDS = ("MATH", "FLASH_ATTENTION", "EFFICIENT_ATTENTION", "CUDNN_ATTENTION")
CPU_MAX_DENSE_L = 2048          # keeps a laptop CPU smoke from allocating multi-GB score matrices


def make_inputs(L, dtype, dev, seed=6304):
    g = torch.Generator(device="cpu").manual_seed(seed + L)
    q, k, v, dout = (torch.randn(B, H, L, D, generator=g) for _ in range(4))
    return {"q32": q.to(dev), "k32": k.to(dev), "v32": v.to(dev), "dout32": dout.to(dev),
            "q": q.to(dev, dtype), "k": k.to(dev, dtype), "v": v.to(dev, dtype), "dout": dout.to(dev, dtype)}


def variants(dev):
    """name -> callable(q, k, v) and the forced SDPA backend (None = PyTorch's choice)."""
    out = {"dense": (lambda q, k, v: ops.dense_attention(q, k, v), None),
           "tiled": (lambda q, k, v: ops.tiled_attention(q, k, v, block_q=TILE[0], block_k=TILE[1]), None),
           "tiled_autograd": (lambda q, k, v: ops.tiled_attention(q, k, v, block_q=TILE[0], block_k=TILE[1],
                                                                  backward="autograd"), None),
           "sdpa_default": (lambda q, k, v: ops.sdpa_attention(q, k, v), None)}
    for name in SDPA_BACKENDS:
        out[f"sdpa_force_{name.lower()}"] = (lambda q, k, v: ops.sdpa_attention(q, k, v), name)
    return out


def forced(backend):
    """Context manager forcing one SDPA backend (or a no-op)."""
    import contextlib
    if backend is None:
        return contextlib.nullcontext()
    from torch.nn.attention import SDPBackend, sdpa_kernel
    return sdpa_kernel(getattr(SDPBackend, backend))


def errors(x, ref):
    x, ref = x.detach().float(), ref.detach().float()
    diff = (x - ref)
    return {"max_abs": diff.abs().max().item(), "mean_abs": diff.abs().mean().item(),
            "rel_fro": (diff.norm() / ref.norm().clamp_min(1e-30)).item(), "finite": bool(torch.isfinite(x).all())}


def classify_backend(names):
    """Map profiler op/kernel names to an SDPA backend label."""
    joined = " ".join(names).lower()
    found = []
    for key, label in (("cudnn_attention", "cudnn"), ("flash_attention", "flash"), ("flash_fwd", "flash"),
                       ("efficient_attention", "efficient"), ("fmha", "efficient"),
                       ("scaled_dot_product_attention_math", "math")):
        if key in joined and label not in found:
            found.append(label)
    return found or ["unknown"]


def profile_backend(fn, q, k, v, dout):
    """Run one forward+backward under torch.profiler and return the SDPA-related op and kernel names."""
    from torch.profiler import ProfilerActivity, profile
    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if q.is_cuda else [])
    qq, kk, vv = (t.detach().clone().requires_grad_(True) for t in (q, k, v))
    with profile(activities=acts) as prof:
        out = fn(qq, kk, vv)
        torch.autograd.grad(out, (qq, kk, vv), dout)
    names = sorted({e.key for e in prof.key_averages()})
    relevant = [n for n in names if any(s in n.lower() for s in ("attention", "fmha", "flash", "sdp", "softmax"))]
    return {"dispatched": classify_backend(relevant), "op_and_kernel_names": relevant[:40]}


def status_of(exc):
    msg = str(exc)
    if isinstance(exc, torch.OutOfMemoryError) or "out of memory" in msg.lower():
        return "oom"
    if any(s in msg for s in ("No available kernel", "No viable backend", "not supported", "Unsupported",
                              "unsupported")):
        return "unsupported"
    return "error"


def run_variant(name, fn, backend, x, ref, repeats, warmup, dev):
    row = {"variant": name, "forced_backend": backend}
    L = x["q"].shape[-2]
    if dev.type == "cpu" and name in ("dense", "tiled_autograd", "sdpa_force_math") and L > CPU_MAX_DENSE_L:
        row.update(status="skipped", reason=f"CPU run: L={L} > {CPU_MAX_DENSE_L} would materialise an L x L matrix")
        return row
    statuses = {}

    def attempt(part, body):
        """Run one part (correctness / forward timing / forward+backward timing); OOM or unsupported is recorded."""
        try:
            with forced(backend):
                body()
            statuses[part] = "ok"
        except Exception as exc:  # OOM / unsupported backend are results, not crashes
            statuses[part] = status_of(exc)
            row.setdefault("errors_by_part", {})[part] = f"{type(exc).__name__}: {str(exc)[:400]}"
            if statuses[part] == "error":
                row.setdefault("tracebacks", {})[part] = traceback.format_exc()[-1500:]
        finally:
            if dev.type == "cuda":
                torch.cuda.empty_cache()

    def correctness():
        q, k, v = (x[n].detach().clone().requires_grad_(True) for n in ("q", "k", "v"))
        out = fn(q, k, v)
        row["errors"] = {"out": errors(out, ref["out"])}
        dq, dk, dv = torch.autograd.grad(out, (q, k, v), x["dout"])
        row["errors"].update(dq=errors(dq, ref["dq"]), dk=errors(dk, ref["dk"]), dv=errors(dv, ref["dv"]))
        if name.startswith("sdpa"):
            del out, dq, dk, dv
            row["backend"] = profile_backend(fn, x["q"], x["k"], x["v"], x["dout"])

    def fwd():
        with torch.no_grad():
            return fn(x["q"], x["k"], x["v"])

    def fwd_bwd():
        q, k, v = (x[n].detach().requires_grad_(True) for n in ("q", "k", "v"))
        return torch.autograd.grad(fn(q, k, v), (q, k, v), x["dout"])

    def timing(label, f):
        def body():
            reset_peak()
            base = torch.cuda.memory_allocated() / 2**20 if dev.type == "cuda" else None
            t = timed(f, repeats=repeats, warmup=warmup)
            row[label] = {**t, **peak_memory(), "baseline_allocated_mb": base}
        return body

    attempt("correctness", correctness)
    if statuses["correctness"] == "unsupported":
        row["status"] = "unsupported"
        return row
    attempt("forward", timing("forward", fwd))
    attempt("forward_backward", timing("forward_backward", fwd_bwd))
    row["status_by_part"] = statuses
    row["status"] = "ok" if all(v == "ok" for v in statuses.values()) else \
        next(v for v in ("oom", "error", "unsupported") if v in statuses.values())
    return row


def run_grid(lengths, repeats, warmup, force=False):
    dev = device()
    for dname, dtype in DTYPES.items():
        for L in lengths:
            path = OUT / "grid" / f"{dname}_L{L}.json"
            if path.exists() and not force:
                print("skip", path.name)
                continue
            seed_all()
            x = make_inputs(L, dtype, dev)
            t0 = time.perf_counter()
            # reference from the FP16-rounded values (upcast) so FP16 errors measure arithmetic, not input rounding
            o, dq, dk, dv = ops.reference_attention(x["q"].float(), x["k"].float(), x["v"].float(),
                                                    grad_out=x["dout"].float())
            ref = {"out": o, "dq": dq, "dk": dk, "dv": dv}
            rows = []
            for name, (fn, backend) in variants(dev).items():
                row = run_variant(name, fn, backend, x, ref, repeats, warmup, dev)
                row.update(dtype=dname, L=L, B=B, H=H, d=D, tile=list(TILE))
                rows.append(row)
                fw = row.get("forward", {}).get("median_ms")
                fb = row.get("forward_backward", {}).get("median_ms")
                print(f"{dname} L={L} {name:28s} {row['status']:12s} fwd={fw} fwd+bwd={fb} "
                      f"out_err={row.get('errors', {}).get('out', {}).get('max_abs')}", flush=True)
            theory = {"dense_score_matrix_mb_fp32": ops.score_matrix_bytes(B, H, L) / 2**20,
                      "tiled_state_mb": (B * H * L * (D + 2) * 4) / 2**20,
                      "tiled_autograd_stored_tiles_note": "autograd keeps every causal score/probability tile: "
                                                          "~L^2/2 entries per head per stored tensor"}
            write_json(path, {"rows": rows, "theory": theory, "seconds": time.perf_counter() - t0})
            del x, ref
            if dev.type == "cuda":
                torch.cuda.empty_cache()


# ----------------------------------------------------------------------------------------------- checks


def causality_check(lengths=(256, 1024)):
    """Perturb K/V at positions > t0 and check rows <= t0 are unchanged (should be exactly 0 difference)."""
    dev, rows = device(), []
    for dname, dtype in DTYPES.items():
        for L in lengths:
            x = make_inputs(L, dtype, dev)
            t0 = L // 2
            k2, v2 = x["k"].clone(), x["v"].clone()
            g = torch.Generator(device="cpu").manual_seed(1)
            k2[..., t0 + 1:, :] += 5 * torch.randn(k2[..., t0 + 1:, :].shape, generator=g).to(dev, dtype)
            v2[..., t0 + 1:, :] += 5 * torch.randn(v2[..., t0 + 1:, :].shape, generator=g).to(dev, dtype)
            for name, (fn, backend) in variants(dev).items():
                try:
                    with forced(backend), torch.no_grad():
                        a, b = fn(x["q"], x["k"], x["v"]), fn(x["q"], k2, v2)
                    rows.append({"dtype": dname, "L": L, "variant": name, "t0": t0,
                                 "max_abs_change_rows_le_t0": (a[..., :t0 + 1, :] - b[..., :t0 + 1, :]).abs().max().item(),
                                 "max_abs_change_rows_gt_t0": (a[..., t0 + 1:, :] - b[..., t0 + 1:, :]).abs().max().item()})
                except Exception as exc:
                    rows.append({"dtype": dname, "L": L, "variant": name, "status": status_of(exc), "error": str(exc)[:200]})
    return rows


def tile_sweep(L=1024, tiles=((32, 32), (64, 64), (128, 128), (256, 256), (64, 128), (128, 64), (100, 37))):
    dev, rows = device(), []
    for dname, dtype in DTYPES.items():
        x = make_inputs(L, dtype, dev)
        o, dq, dk, dv = ops.reference_attention(x["q"].float(), x["k"].float(), x["v"].float(),
                                                grad_out=x["dout"].float())
        for bq, bk in tiles:
            q, k, v = (x[n].detach().clone().requires_grad_(True) for n in ("q", "k", "v"))
            out = ops.tiled_attention(q, k, v, block_q=bq, block_k=bk)
            g = torch.autograd.grad(out, (q, k, v), x["dout"])
            rows.append({"dtype": dname, "L": L, "block_q": bq, "block_k": bk, "out": errors(out, o),
                         "dq": errors(g[0], dq), "dk": errors(g[1], dk), "dv": errors(g[2], dv)})
    return rows


def extreme_and_masked():
    """Extreme logits (|s| up to ~4.5e3 and ~5e4, the latter near the FP16 max 65504) and all-masked rows.
    Reference: float64 on CPU from the same (dtype-rounded) inputs."""
    dev, rows = device(), []
    L = 256
    for case, c in (("extreme_scores_c30", 30.0), ("scores_near_fp16_max_c100", 100.0)):
        for dname, dtype in DTYPES.items():
            x = make_inputs(L, torch.float32, dev)
            q, k, v = (x[n] * (c if n != "v32" else 1.0) for n in ("q32", "k32", "v32"))
            ref = ops.reference_attention(q.cpu().to(dtype).double(), k.cpu().to(dtype).double(),
                                          v.cpu().to(dtype).double(), dtype=torch.float64).to(dev)
            score_absmax = ((q.double() @ k.double().transpose(-1, -2)).abs().max() / math.sqrt(D)).item()
            # naive softmax without max subtraction, to show why the stable form matters
            s = (q.to(dtype) @ k.to(dtype).transpose(-1, -2)).float() / math.sqrt(D)
            causal = torch.ones(L, L, dtype=torch.bool, device=dev).tril()
            naive = torch.exp(s).masked_fill(~causal, 0)
            naive = (naive / naive.sum(-1, keepdim=True)) @ v.float()
            row = {"case": case, "dtype": dname, "L": L, "scale_c": c, "max_abs_true_score": score_absmax,
                   "naive_softmax_finite": bool(torch.isfinite(naive).all()), "variants": {}}
            extra = {"dense_fp32scores": (lambda q, k, v: ops.dense_attention(q, k, v, fp32_scores=True), None),
                     "tiled_fp32scores": (lambda q, k, v: ops.tiled_attention(q, k, v, fp32_scores=True), None)}
            for name, (fn, backend) in {**variants(dev), **extra}.items():
                try:
                    qq, kk, vv = (t.to(dtype).detach().clone().requires_grad_(True) for t in (q, k, v))
                    with forced(backend):
                        out = fn(qq, kk, vv)
                        grads = torch.autograd.grad(out, (qq, kk, vv), torch.ones_like(out))
                    row["variants"][name] = {"out": errors(out, ref),
                                             "grads_finite": all(bool(torch.isfinite(g).all()) for g in grads)}
                except Exception as exc:
                    row["variants"][name] = {"status": status_of(exc), "error": str(exc)[:200]}
            rows.append(row)
    # all-masked rows: user mask blocks every key for queries 10..19 (and half the keys elsewhere)
    for dname, dtype in DTYPES.items():
        x = make_inputs(L, dtype, dev)
        g = torch.Generator(device="cpu").manual_seed(2)
        mask = (torch.rand(L, L, generator=g) > 0.5).to(dev)
        mask[torch.arange(L), torch.arange(L)] = True
        mask[10:20, :] = False
        row = {"case": "all_masked_rows_10_19", "dtype": dname, "L": L,
               "defined_behaviour": "ours: output 0 and gradient 0 for rows with no allowed key", "variants": {}}
        for name, fn in (("dense", ops.dense_attention), ("tiled", ops.tiled_attention),
                         ("tiled_autograd", lambda *a, **kw: ops.tiled_attention(*a, backward="autograd", **kw)),
                         ("sdpa_default", ops.sdpa_attention)):
            try:
                qq, kk, vv = (x[n].detach().clone().requires_grad_(True) for n in ("q", "k", "v"))
                out = fn(qq, kk, vv, mask=mask)
                grads = torch.autograd.grad(out, (qq, kk, vv), x["dout"])
                masked = out[..., 10:20, :].float()
                row["variants"][name] = {"masked_rows_all_zero": bool((masked == 0).all()),
                                         "masked_rows_nan": bool(torch.isnan(masked).any()),
                                         "masked_rows_absmax": masked.nan_to_num(0).abs().max().item(),
                                         "other_rows_finite": bool(torch.isfinite(out[..., 20:, :]).all()),
                                         "grads_finite": all(bool(torch.isfinite(gr).all()) for gr in grads),
                                         "dq_masked_rows_absmax": grads[0][..., 10:20, :].float().nan_to_num(0).abs().max().item()}
                if name != "dense":
                    ref = ops.dense_attention(x["q"], x["k"], x["v"], mask=mask)
                    row["variants"][name]["max_abs_vs_dense_other_rows"] = (
                        (out[..., 20:, :] - ref[..., 20:, :]).float().abs().nan_to_num(float("inf")).max().item())
            except Exception as exc:
                row["variants"][name] = {"status": status_of(exc), "error": str(exc)[:200]}
        rows.append(row)
    return rows


def aggregate(lengths):
    rows, missing = [], []
    for dname in DTYPES:
        for L in lengths:
            p = OUT / "grid" / f"{dname}_L{L}.json"
            if p.exists():
                rows.extend(read_json(p)["rows"])
            else:
                missing.append(p.name)
    table = [{"dtype": r["dtype"], "L": r["L"], "variant": r["variant"], "status": r["status"],
              "status_by_part": r.get("status_by_part"),
              "dispatched": r.get("backend", {}).get("dispatched"),
              "fwd_ms": r.get("forward", {}).get("median_ms"), "fwd_bwd_ms": r.get("forward_backward", {}).get("median_ms"),
              "fwd_peak_alloc_mb": r.get("forward", {}).get("peak_allocated_mb"),
              "fwd_bwd_peak_alloc_mb": r.get("forward_backward", {}).get("peak_allocated_mb"),
              "fwd_bwd_peak_reserved_mb": r.get("forward_backward", {}).get("peak_reserved_mb"),
              "out_max_abs": r.get("errors", {}).get("out", {}).get("max_abs"),
              "dq_max_abs": r.get("errors", {}).get("dq", {}).get("max_abs")} for r in rows]
    return rows, table, missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="CPU smoke: L in {256, 512}, 2 repetitions")
    ap.add_argument("--lengths", type=int, nargs="*")
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--force", action="store_true", help="recompute grid files that already exist")
    args = ap.parse_args()
    global OUT
    lengths = tuple(args.lengths or ((256, 512) if args.quick else LENGTHS))
    repeats, warmup = (2, 1) if args.quick else (args.repeats, 3)
    if args.quick:
        OUT = OUT / "quick"
    run_grid(lengths, repeats, warmup, force=args.force)
    checks_path = OUT / "edge_cases.json"
    if not checks_path.exists() or args.force:
        write_json(checks_path, {"causality": causality_check((256,) if args.quick else (256, 1024)),
                                 "extreme_and_masked": extreme_and_masked()})
    tiles_path = OUT / "tiles.json"
    if not tiles_path.exists() or args.force:
        write_json(tiles_path, {"rows": tile_sweep(256 if args.quick else 1024)})
    rows, table, missing = aggregate(lengths)
    write_jsonl(OUT / "rows.jsonl.gz", rows)
    write_json(OUT / "summary.json", {
        "shape": {"B": B, "H": H, "d": D}, "lengths": lengths, "dtypes": list(DTYPES), "tile": TILE,
        "timing": {"warmup": warmup, "repeats": repeats, "unit": "ms", "sync": "torch.cuda.synchronize"},
        "reference": "chunked dense FP32 attention on the (rounded) inputs; float64 for edge cases",
        "notes": {"tiled": "Python online-softmax forward + exact recomputing backward (custom autograd.Function); "
                           "not a fused FlashAttention kernel",
                  "tiled_autograd": "same forward under plain autograd: stores all score/probability tiles",
                  "sdpa_force_*": "torch.nn.attention.sdpa_kernel forcing one backend; unsupported/oom recorded"},
        "missing_grid_files": missing, "table": table, "device": str(device()),
        "provenance": provenance({"task": "2A", "quick": args.quick})})
    print("wrote", OUT / "summary.json")


if __name__ == "__main__":
    main()
