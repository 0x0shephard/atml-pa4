"""Task 2B: train / evaluate the MQAR models, plus the theory table and the forward-only inference sweep.

python -m task2_attention.train_mqar --group all                    # every required run (42 = 14 configs x 3 seeds)
python -m task2_attention.train_mqar --group B1 --shard 0/2         # half of B1 (one GPU lane)
python -m task2_attention.train_mqar --configs dense:16:mixed:6304 gated:16:mixed:6305
python -m task2_attention.train_mqar --group B1 --eval-only         # re-evaluate saved checkpoints (incl. W=64 control)
python -m task2_attention.train_mqar --theory                       # attended pairs / state bytes / reachability
python -m task2_attention.train_mqar --sweep                        # forward-only T in {256, 1024, 4096, 8192}
python -m task2_attention.train_mqar --group all --limit 20         # smoke: 20 updates, 64 eval sequences per set
Config spec: arch:K:regime:seed with arch in {dense, window, localdil, linear, gated}.

Fixed protocol (identical for every architecture): AdamW(lr 8e-4, betas (0.9, 0.999), weight decay 0.01 on all
parameters), batch 32, 4,500 updates, linear warm-up over 200 updates then linear decay to 15% of the peak at update
4,500, global-norm clipping 1.0, FP32 training. Loss: cross-entropy over the 256-way head at the K query positions
only, target = the value id stored at that same position (query-position classification, not next-token LM).
Prediction = argmax over all 256 logits (a non-value prediction counts as wrong).

Training stream: make_example('train', K, regime, index) with index = (seed - 6304) * 144000 + 32 * (update - 1) + slot,
so each seed sees a disjoint, deterministic stream and all architectures with the same (K, regime, seed) see exactly
the same examples. Streams are generated once (multiprocessing) and cached under .cache/task2_streams/.
Learning-curve checkpoints (500, 1000, 1500, 2000, 3000, 4500) are evaluated on the frozen DEVELOPMENT file; the
frozen TEST file (1,024 sequences per (K, regime), all 9 sets) is evaluated once, after the final update.
"""
from __future__ import annotations

import argparse
import os
import time
from multiprocessing import Pool

import numpy as np
import torch
import torch.nn.functional as F

from common.io import DATA, OUTPUTS, RESULTS, ROOT, read_jsonl, write_json, write_jsonl
from common.runtime import peak_memory, provenance, reset_peak, seed_all, sync, timed
from task2_attention import mqar_model as mm
from task2_attention.mqar_generator import make_example

OUT = RESULTS / "task2" / "B"
CKPT = OUTPUTS / "task2" / "B"
STREAMS = ROOT / ".cache" / "task2_streams"
STEPS, BATCH, PEAK_LR, WD, WARMUP, FINAL_FRAC, CLIP = 4500, 32, 8e-4, 0.01, 200, 0.15, 1.0
EVAL_AT = (500, 1000, 1500, 2000, 3000, 4500)
SEEDS = (6304, 6305, 6306)
KS, REGIMES = (4, 8, 16), ("near", "far", "mixed")
DIST_BINS = ((0, 32), (32, 64), (64, 128), (128, 256))
B3_PREDICTION = ("write gating reduces interference from filler tokens, so K=16 mixed accuracy should exceed the "
                 "ungated ELU+1 linear model at matched state")

_BASE = [("dense", 4, "mixed"), ("dense", 8, "mixed"), ("dense", 16, "mixed"), ("dense", 16, "near"),
         ("window", 4, "near"), ("window", 8, "near"), ("window", 16, "near"), ("window", 16, "mixed")]
_B2 = [("linear", 4, "mixed"), ("linear", 8, "mixed"), ("linear", 16, "mixed"),
       ("localdil", 4, "mixed"), ("localdil", 16, "mixed")]
_B3 = [("gated", 16, "mixed")]
GROUPS = {name: [f"{a}:{k}:{r}:{s}" for s in SEEDS for a, k, r in base]          # seed-major ordering
          for name, base in (("B1", _BASE), ("B2", _B2), ("B3", _B3), ("all", _BASE + _B2 + _B3))}


def parse(spec):
    arch, k, regime, seed = spec.split(":")
    assert arch in mm.ARCHS and int(k) in KS and regime in REGIMES, spec
    return arch, int(k), regime, int(seed)


def run_name(arch, k, regime, seed):
    return f"{arch}_K{k}_{regime}_s{seed}"


def lr_at(update):
    """Learning rate for optimizer update number `update` (1-based)."""
    if update <= WARMUP:
        return PEAK_LR * update / WARMUP
    frac = (update - WARMUP) / (STEPS - WARMUP)
    return PEAK_LR * (1.0 - (1.0 - FINAL_FRAC) * frac)


# ----------------------------------------------------------------------------------------------- data


def _encode(examples):
    """List of generator/frozen records -> dict of numpy arrays (all records must share K)."""
    k = examples[0]["K"]
    assert all(e["K"] == k for e in examples)
    return {"tokens": np.array([e["tokens"] for e in examples], dtype=np.uint8),
            "qpos": np.array([e["query_positions"] for e in examples], dtype=np.int16),
            "ans": np.array([e["answer_ids"] for e in examples], dtype=np.uint8),
            "src": np.array([e["source_positions"] for e in examples], dtype=np.int16),
            "dist": np.array([e["distances"] for e in examples], dtype=np.int16)}


def _gen(args):
    k, regime, idx = args
    e = make_example("train", k, regime, idx)       # make_example runs the generator's own validate()
    return e


def train_stream(k, regime, seed, n):
    """Deterministic per-seed training stream of n examples (cached .npz)."""
    first = (seed - SEEDS[0]) * STEPS * BATCH
    path = STREAMS / f"train_K{k}_{regime}_first{first}_n{n}.npz"
    if path.exists():
        return dict(np.load(path)), first
    t0 = time.time()
    jobs = [(k, regime, first + i) for i in range(n)]
    workers = max(1, min(8, os.cpu_count() or 1))
    if workers > 1 and n > 2000:
        with Pool(workers) as pool:
            examples = pool.map(_gen, jobs, chunksize=1000)
    else:
        examples = [_gen(j) for j in jobs]
    data = _encode(examples)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + f".tmp{os.getpid()}.npz")
    np.savez(tmp, **data)
    tmp.replace(path)
    print(f"generated stream K={k} {regime} seed={seed} n={n} in {time.time() - t0:.1f}s", flush=True)
    return data, first


def frozen(split, limit=None):
    """Frozen dev/test file -> {(K, regime): (records, arrays)}; `limit` keeps the first N per set (smoke only)."""
    rows = read_jsonl(DATA / "mqar" / f"mqar_{split}.jsonl.gz")
    sets = {}
    for r in rows:
        sets.setdefault((r["K"], r["regime"]), []).append(r)
    return {key: (recs[:limit], _encode(recs[:limit])) for key, recs in sorted(sets.items())}


def to_batch(arr, idx, dev):
    tokens = torch.as_tensor(arr["tokens"][idx], dtype=torch.long, device=dev)
    labels = torch.full_like(tokens, -100)
    labels.scatter_(1, torch.as_tensor(arr["qpos"][idx], dtype=torch.long, device=dev),
                    torch.as_tensor(arr["ans"][idx], dtype=torch.long, device=dev))
    return tokens, labels


# ----------------------------------------------------------------------------------------------- evaluation


def dist_bin(d):
    for lo, hi in DIST_BINS:
        if lo <= d < hi:
            return f"[{lo},{hi})"
    return "other"


@torch.no_grad()
def evaluate(model, sets, dev, arch=None, impl=None, per_query=False, batch=512):
    """Accuracy/loss on every (K, regime) set. `arch`/`impl` override the attention at test time only."""
    model.eval()
    summary, rows = {}, []
    for (k, regime), (recs, arr) in sets.items():
        correct = total = 0
        loss_sum = 0.0
        bins = {}
        for s in range(0, len(recs), batch):
            idx = np.arange(s, min(len(recs), s + batch))
            tokens, _ = to_batch(arr, idx, dev)
            logits = model(tokens, arch=arch, impl=impl).float()
            qpos = torch.as_tensor(arr["qpos"][idx], dtype=torch.long, device=dev)
            ans = torch.as_tensor(arr["ans"][idx], dtype=torch.long, device=dev)
            lq = logits.gather(1, qpos[..., None].expand(-1, -1, logits.shape[-1]))      # [b, K, 256]
            loss = F.cross_entropy(lq.reshape(-1, lq.shape[-1]), ans.reshape(-1), reduction="none").view_as(ans)
            pred = lq.argmax(-1)
            ok = (pred == ans)
            correct += int(ok.sum())
            total += ok.numel()
            loss_sum += float(loss.sum())
            ok_np, pred_np, loss_np = ok.cpu().numpy(), pred.cpu().numpy(), loss.cpu().numpy()
            for bi, i in enumerate(idx):
                for j in range(k):
                    d = int(arr["dist"][i, j])
                    b = bins.setdefault(dist_bin(d), [0, 0])
                    b[0] += int(ok_np[bi, j])
                    b[1] += 1
                    if per_query:
                        rows.append({"id": recs[i]["id"], "K": k, "regime": regime, "query_pos": int(arr["qpos"][i, j]),
                                     "source_pos": int(arr["src"][i, j]), "distance": d, "answer": int(arr["ans"][i, j]),
                                     "pred": int(pred_np[bi, j]), "correct": bool(ok_np[bi, j]),
                                     "loss": float(loss_np[bi, j])})
        summary[f"K{k}_{regime}"] = {"K": k, "regime": regime, "acc": correct / total, "loss": loss_sum / total,
                                     "queries": total, "sequences": len(recs),
                                     "dist_bins": {b: {"acc": c / n, "n": n} for b, (c, n) in sorted(bins.items())}}
    model.train()
    return summary, rows


def reachability(sets, arch):
    """Fraction of test queries whose value token (source+1) is reachable from the query in 2 layers."""
    reach = mm.reach_matrix(arch).numpy()
    out = {}
    for (k, regime), (_, arr) in sets.items():
        q, s = arr["qpos"].astype(int), arr["src"].astype(int) + 1
        out[f"K{k}_{regime}"] = float(reach[q, s].mean())
    return out


# ----------------------------------------------------------------------------------------------- training


def train_one(spec, steps, eval_limit, dev, out_root, ckpt_root):
    arch, k, regime, seed = parse(spec)
    name = run_name(arch, k, regime, seed)
    out_dir, ckpt_dir = out_root / "runs" / name, ckpt_root / name
    if (out_dir / "summary.json").exists():
        print("skip", name, "(done)")
        return
    print("==", name, flush=True)
    stream, first = train_stream(k, regime, seed, steps * BATCH)
    dev_sets = frozen("development", eval_limit)
    seed_all(seed)
    model = mm.MQARModel(arch).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=PEAK_LR, betas=(0.9, 0.999), weight_decay=WD)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: lr_at(step + 1) / PEAK_LR)
    gpu_stream = {key: torch.as_tensor(v, device=dev) for key, v in stream.items() if key in ("tokens", "qpos", "ans")}
    eval_at = EVAL_AT if steps == STEPS else tuple(sorted({max(1, steps // 2), steps}))
    log, curve = [], []
    train_seconds, run_loss, run_acc, n_avg = 0.0, 0.0, 0.0, 0
    reset_peak()
    model.train()
    for update in range(1, steps + 1):
        sync()
        t0 = time.perf_counter()
        sl = slice((update - 1) * BATCH, update * BATCH)
        tokens = gpu_stream["tokens"][sl].long()
        qpos, ans = gpu_stream["qpos"][sl].long(), gpu_stream["ans"][sl].long()
        logits = model(tokens)
        lq = logits.gather(1, qpos[..., None].expand(-1, -1, logits.shape[-1]))
        loss = F.cross_entropy(lq.reshape(-1, lq.shape[-1]), ans.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
        opt.step()
        sched.step()
        sync()
        train_seconds += time.perf_counter() - t0
        run_loss += loss.item()
        run_acc += (lq.argmax(-1) == ans).float().mean().item()
        n_avg += 1
        if update % 50 == 0 or update == steps:
            log.append({"update": update, "train_loss": run_loss / n_avg, "train_acc": run_acc / n_avg,
                        "lr": opt.param_groups[0]["lr"], "grad_norm_preclip": float(gnorm),
                        "train_seconds": train_seconds})
            run_loss = run_acc = 0.0
            n_avg = 0
        if update in eval_at:
            dev_summary, _ = evaluate(model, dev_sets, dev)
            curve.append({"update": update, "train_seconds": train_seconds,
                          "dev": {key: {"acc": v["acc"], "loss": v["loss"]} for key, v in dev_summary.items()}})
            mixed = dev_summary.get(f"K{k}_{regime}", {}).get("acc")
            print(f"  {name} update {update} loss {loss.item():.4f} dev acc K{k} {regime}={mixed}", flush=True)
    train_memory = peak_memory()
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    from safetensors.torch import save_file
    save_file({key: v.detach().cpu().contiguous() for key, v in model.state_dict().items()},
              str(ckpt_dir / "model.safetensors"))
    test_sets = frozen("test", eval_limit)
    t0 = time.perf_counter()
    test_summary, rows = evaluate(model, test_sets, dev, per_query=True)
    eval_seconds = time.perf_counter() - t0
    write_jsonl(out_dir / "test_queries.jsonl.gz", rows)
    extra = {}
    if arch == "dense":     # isolation control: same trained weights, W=64 window imposed at test time only
        ctrl, ctrl_rows = evaluate(model, test_sets, dev, arch="window", impl="mask", per_query=True)
        write_jsonl(out_dir / "test_queries_testtime_window64.jsonl.gz", ctrl_rows)
        extra["test_testtime_window64"] = ctrl
    params = mm.count_params(model)
    th = mm.theory()[arch]
    summary = {
        "run": name, "arch": arch, "K_train": k, "regime_train": regime, "seed": seed,
        "protocol": {"updates": steps, "batch": BATCH, "optimizer": "AdamW", "peak_lr": PEAK_LR, "betas": [0.9, 0.999],
                     "weight_decay": WD, "weight_decay_applies_to": "all parameters", "warmup": WARMUP,
                     "final_lr_fraction": FINAL_FRAC, "clip_global_norm": CLIP, "precision": "fp32",
                     "eval_at": list(eval_at), "loss": "CE at query positions vs value id at same position",
                     "full_protocol": steps == STEPS},
        "train_stream": {"split": "train", "K": k, "regime": regime, "first_index": first,
                         "last_index": first + steps * BATCH - 1, "generator": "task2_attention/mqar_generator.py"},
        "params": params, "theory": th,
        "chance": {"label_space_1_over_64": 1 / 64, **{f"random_present_value_K{kk}": 1 / kk for kk in KS}},
        "curve_dev": curve, "train_log": log, "train_seconds": train_seconds,
        "updates_per_second": steps / train_seconds, "train_memory": train_memory,
        "test": test_summary, "test_eval_seconds": eval_seconds, "eval_limit_per_set": eval_limit,
        "reachable_value_fraction_2layers": reachability(test_sets, arch),
        "checkpoint": str((ckpt_dir / "model.safetensors").relative_to(ROOT)), **extra,
        "provenance": provenance({"task": "2B", "device": str(dev)})}
    if arch == "gated":
        base = mm.count_params(mm.MQARModel("linear"))
        summary["intervention"] = {
            "name": "selective write-gated ELU+1 linear attention",
            "prediction_stated_before_evaluation": B3_PREDICTION,
            "comparator": "linear (ELU+1) at K=16 mixed, same seeds",
            "extra_params": params - base, "extra_params_fraction": (params - base) / base,
            "persistent_state_bytes_per_layer": th["state_bytes_per_layer"],
            "comparator_state_bytes_per_layer": mm.theory()["linear"]["state_bytes_per_layer"],
            "selection_rule": "none: fixed design, no hyperparameter search; any choice would use the development "
                              "file only"}
    write_json(out_dir / "summary.json", summary)
    key = f"K{k}_{regime}"
    print(f"done {name}: test acc {key}={test_summary[key]['acc']:.4f} "
          f"({train_seconds:.1f}s train, {steps / train_seconds:.1f} upd/s)", flush=True)


def eval_only(spec, eval_limit, dev, out_root, ckpt_root):
    """Reload a saved checkpoint and redo the final test evaluation (and the dense W=64 control)."""
    arch, k, regime, seed = parse(spec)
    name = run_name(arch, k, regime, seed)
    out_dir, path = out_root / "runs" / name, ckpt_root / name / "model.safetensors"
    if not path.exists():
        print("no checkpoint for", name)
        return
    from safetensors.torch import load_file
    model = mm.MQARModel(arch).to(dev)
    model.load_state_dict(load_file(str(path)))
    sets = frozen("test", eval_limit)
    test, rows = evaluate(model, sets, dev, per_query=True)
    write_jsonl(out_dir / "test_queries.jsonl.gz", rows)
    res = {"run": name, "test": test, "checkpoint": str(path.relative_to(ROOT)), "eval_limit_per_set": eval_limit,
           "provenance": provenance({"task": "2B-eval-only"})}
    if arch == "dense":
        res["test_testtime_window64"], crow = evaluate(model, sets, dev, arch="window", impl="mask", per_query=True)
        write_jsonl(out_dir / "test_queries_testtime_window64.jsonl.gz", crow)
    write_json(out_dir / "eval_only.json", res)
    print("re-evaluated", name)


# ----------------------------------------------------------------------------------------------- theory, sweep


def write_theory(out_root, eval_limit):
    th = mm.theory()
    sets = frozen("test", eval_limit)
    th["_reachable_value_fraction_2layers"] = {a: reachability(sets, a) for a in mm.ARCHS}
    th["_notes"] = {"attended_pairs": "per layer, summed over 4 heads, T=256 (dense = 4 x T(T+1)/2)",
                    "state_bytes": "per sequence, FP32: K/V of positions a decoder must keep, or (S, z) states",
                    "reachability": "value token at source+1 reachable from the query through 2 layers of the "
                                    "union of head patterns; window: 2(W-1)=126 max distance"}
    write_json(out_root / "theory.json", th)
    print("wrote", out_root / "theory.json")


SWEEP_VARIANTS = (("dense", "sdpa_causal", "no mask tensor; SDPA is_causal (backend may still form score tiles)"),
                  ("window", "mask", "materialises a dense [H, T, T] boolean mask; dense score compute"),
                  ("window", "blocked", "blocks of 64 queries x 128 keys; no T x T tensor"),
                  ("localdil", "mask", "materialises a dense [H, T, T] boolean mask; dense score compute"),
                  ("localdil", "blocked", "local heads blocked; dilated heads = blocked window per residue mod 4"),
                  ("linear", "chunked", "chunk 64: intra-chunk 64x64 + T/64 prefix states of 32x32 per head"),
                  ("linear", "cumsum", "materialises a 32x32 prefix state for every position (T x 32 x 32 per head)"),
                  ("linear", "quadratic", "materialises a T x T masked kernel matrix"),
                  ("gated", "chunked", "as linear/chunked plus a [T, 4] gate"))


def sweep(out_root, lengths, batch, dev, repeats):
    """Forward-only inference cost of the attention operators with random embeddings (random weights)."""
    rows = []
    for T in lengths:
        for arch, impl, note in SWEEP_VARIANTS:
            seed_all()
            model = mm.MQARModel(arch).to(dev).eval()
            x = torch.randn(batch, T, mm.D_MODEL, device=dev)
            impl_arg = None if impl == "sdpa_causal" else impl
            row = {"T": T, "arch": arch, "impl": impl, "batch": batch, "heads": mm.N_HEADS, "d_model": mm.D_MODEL,
                   "materialises": note, "dtype": "float32"}
            try:
                fn = lambda: model(embeddings=x, impl=impl_arg)
                with torch.no_grad():
                    reset_peak()
                    t = timed(fn, repeats=repeats, warmup=3 if repeats >= 10 else 1)
                row.update(status="ok", **t, **peak_memory())
            except Exception as exc:
                oom = isinstance(exc, torch.OutOfMemoryError) or "out of memory" in str(exc).lower()
                row.update(status="oom" if oom else "error", error=f"{type(exc).__name__}: {str(exc)[:300]}")
            finally:
                del model, x
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
            print(f"sweep T={T} {arch}/{impl}: {row['status']} {row.get('median_ms')}", flush=True)
            rows.append(row)
    write_json(out_root / "sweep" / "summary.json",
               {"rows": rows, "lengths": lengths, "batch": batch, "repeats": repeats, "unit": "ms",
                "what": "forward only through the 2-block model with random token embeddings and random weights; "
                        "isolates kernel execution from learnability",
                "provenance": provenance({"task": "2B-sweep", "device": str(dev)})})
    print("wrote", out_root / "sweep" / "summary.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="*", default=[])
    ap.add_argument("--group", choices=sorted(GROUPS))
    ap.add_argument("--shard", default="0/1", help="i/n: run configs[i::n] of the selected list")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--theory", action="store_true")
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--sweep-lengths", type=int, nargs="*", default=[256, 1024, 4096, 8192])
    ap.add_argument("--sweep-batch", type=int, default=8)
    ap.add_argument("--limit", type=int, help="smoke: train this many updates, eval 64 sequences per set")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    specs = list(args.configs) + (GROUPS[args.group] if args.group else [])
    i, n = map(int, args.shard.split("/"))
    specs = specs[i::n]
    if args.list:
        print("\n".join(specs))
        return
    smoke = args.limit is not None
    out_root, ckpt_root = (OUT / "smoke", CKPT / "smoke") if smoke else (OUT, CKPT)
    eval_limit = 64 if smoke else None
    if args.theory:
        write_theory(out_root, eval_limit)
    if args.sweep:
        lengths = [256, 1024] if smoke else args.sweep_lengths
        sweep(out_root, lengths, 2 if smoke else args.sweep_batch, dev, 2 if smoke else 10)
    if not args.eval_only:      # generate every training stream up front (CPU only, before any CUDA work)
        for spec in specs:
            arch, k, regime, seed = parse(spec)
            train_stream(k, regime, seed, (args.limit or STEPS) * BATCH)
    for spec in specs:
        if args.eval_only:
            eval_only(spec, eval_limit, dev, out_root, ckpt_root)
        else:
            train_one(spec, args.limit or STEPS, eval_limit, dev, out_root, ckpt_root)


if __name__ == "__main__":
    main()
