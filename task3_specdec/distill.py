"""Steps 3-4: forward-KL policy distillation of the 0.5B student (LoRA) towards the 1.5B target.

Fixed settings (assignment table): seeds 6304/6305; 40,000 teacher-scored response tokens per run =
30,000 math + 10,000 short-form; response caps 192 / 32; temperature 1, top-p 1; microbatch 1; one optimizer update
per 256 teacher-scored tokens (the last update may be shorter); AdamW lr 3e-4 (constant), weight decay 0.01;
frozen FP16 backbones, FP32 LoRA weights and optimizer state, FP16 autocast + dynamic loss scaling, gradients
unscaled before global-norm-1.0 clipping; LoRA r=8, alpha=16, dropout 0 on q/k/v/o_proj.

Objective, identical for both prefix sources: for every supervised response prefix h (the prefix before each scored
response token, including the prefix before EOS) the loss is KL(p_T(.|h) || q_phi(.|h)) over the full common
vocabulary (151,936 logits), summed over the update and divided by the number of supervised tokens in the update.
The sampled token is never used as a hard label.

Prompt schedule: the 800-prompt pool (500 GSM8K train + 300 short-form train). Inside each quota category the
prompts follow a fixed permutation seeded by 6304 (identical for both methods and seeds) and are reused round-robin
after the category is exhausted. Categories are interleaved deterministically: the next presentation comes from the
category that has used the smallest fraction of its quota (ties -> math). The rollout for draw k of category c with
base seed s uses torch seed s * 1,000,003 + offset(c) + k.

Off-policy: --build-pool generates ONE frozen teacher-response pool (rollout base seed 6304) following that rule
until each category holds exactly its quota of teacher tokens (a response cut by the quota is stored as the permitted
prefix, termination "quota"); training then cycles through the pool in stored order up to the quota.
On-policy: each presentation is a fresh rollout of the CURRENT student (rollout base seed = training seed), capped at
min(cap, remaining category quota). If an update boundary falls inside a response, the remainder of that response
is scored after the update (its prefixes came from the pre-update student).

python -m task3_specdec.distill --build-pool [--quick]
python -m task3_specdec.distill --method offpolicy|onpolicy --seed 6304|6305 [--quick]
"""
from __future__ import annotations

import argparse
import contextlib
import random
import time

import torch
import torch.nn.functional as F

from common.io import read_json, write_json
from common.runtime import Stopwatch, device, peak_memory, provenance, reset_peak, seed_all, sync
from task3_specdec.data import (MATH_CAP, SHORT_CAP, chat_ids, check_tokenizers, count_params, eos_ids, freeze,
                                load_role, load_tok, out_dirs, read_rows, role_record, train_pool, write_rows)
from task3_specdec.sampler import target_only_generate

QUOTA = {"math": 30_000, "short": 10_000}
QUICK_QUOTA = {"math": 384, "short": 128}
CAPS = {"math": MATH_CAP, "short": SHORT_CAP}
UPDATE_TOKENS = 256
LR, WEIGHT_DECAY, CLIP_NORM = 3e-4, 0.01, 1.0
LORA = {"r": 8, "lora_alpha": 16, "lora_dropout": 0.0, "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"]}
SCHEDULE_SEED = POOL_SEED = 6304
CATEGORY_OFFSET = {"math": 0, "short": 500_009}
SEEDS = (6304, 6305)


# ---------------------------------------------------------------- schedule


class Schedule:
    """Fixed seeded round-robin permutation inside each category; draw k is perm[k mod n]."""

    def __init__(self, pool, seed=SCHEDULE_SEED):
        self.perm, self.draws = {}, {c: 0 for c in pool}
        for cat, rows in pool.items():
            order = list(range(len(rows)))
            random.Random(f"task3-schedule:{seed}:{cat}").shuffle(order)
            self.perm[cat] = [rows[i] for i in order]

    def next(self, cat):
        k = self.draws[cat]
        self.draws[cat] += 1
        return k, self.perm[cat][k % len(self.perm[cat])]


def next_category(consumed, quota):
    """Category with the smallest used fraction of its quota (math first on ties); None when all are full."""
    open_cats = [c for c in ("math", "short") if consumed[c] < quota[c]]
    return min(open_cats, key=lambda c: consumed[c] / quota[c]) if open_cats else None


def rollout_seed(base, cat, draw):
    return base * 1_000_003 + CATEGORY_OFFSET[cat] + draw


def _generate(model, tok, row, cat, left, seed, eos, cuda):
    """One sampled response capped at min(category cap, remaining category quota)."""
    max_new = min(CAPS[cat], left)
    gen = torch.Generator(device=next(model.parameters()).device).manual_seed(seed)
    with amp(cuda):
        g = target_only_generate(model, chat_ids(tok, row["prompt"]), max_new, eos, gen, timing=False)
    termination = g.stop_reason if (g.stop_reason == "eos" or max_new == CAPS[cat]) else "quota"
    return g.tokens, termination


def amp(cuda):
    return torch.autocast("cuda", dtype=torch.float16) if cuda else contextlib.nullcontext()


# ---------------------------------------------------------------- teacher pool


def pool_paths(quick):
    res_dir, out_dir = out_dirs(quick)
    return out_dir / "teacher_pool.jsonl.gz", res_dir / "distill" / "teacher_pool"


def build_pool(quick=False):
    dest, rdir = pool_paths(quick)
    if (rdir / "summary.json").exists():
        print("skip teacher pool (done)")
        return
    quota = QUICK_QUOTA if quick else QUOTA
    dev = device()
    cuda = dev.type == "cuda"
    tok = load_tok("target")
    tokcheck = check_tokenizers(tok, load_tok("draft"))
    eos = eos_ids(tok)
    reset_peak()
    teacher = freeze(load_role("target", dev))
    partial = dest.with_name("teacher_pool.partial.jsonl.gz")
    records = read_rows(partial) if partial.exists() else []
    sched, consumed = Schedule(train_pool()), {c: 0 for c in quota}
    for r in records:                                   # replay the deterministic schedule when resuming
        sched.next(r["category"])
        consumed[r["category"]] += r["teacher_scored_tokens"]
    started = time.time()
    while (cat := next_category(consumed, quota)) is not None:
        k, row = sched.next(cat)
        seed = rollout_seed(POOL_SEED, cat, k)
        sync()
        t0 = time.perf_counter()
        tokens, termination = _generate(teacher, tok, row, cat, quota[cat] - consumed[cat], seed, eos, cuda)
        sync()
        records.append({"pool_index": len(records), "source_id": row["id"], "category": cat, "draw": k,
                        "rollout_seed": seed, "prompt": row["prompt"], "response_ids": tokens,
                        "termination": termination, "response_tokens": len(tokens),
                        "teacher_scored_tokens": len(tokens), "quota_truncated": termination == "quota",
                        "generation_seconds": time.perf_counter() - t0})
        consumed[cat] += len(tokens)
        if len(records) % 25 == 0:
            write_rows(partial, records)
            print(f"pool {len(records)} records {consumed}", flush=True)
    write_rows(dest, records)
    summary = {"records": len(records), "teacher_scored_tokens": consumed, "quota": quota,
               "teacher_generation_seconds": sum(r["generation_seconds"] for r in records),
               "wall_seconds_this_session": time.time() - started,
               "terminations": {t: sum(r["termination"] == t for r in records) for t in ("eos", "length", "quota")},
               "mean_response_tokens": {c: sum(r["response_tokens"] for r in records if r["category"] == c) /
                                        max(1, sum(r["category"] == c for r in records)) for c in quota},
               "unique_prompts": {c: len({r["source_id"] for r in records if r["category"] == c}) for c in quota},
               "pool_file": str(dest), "rollout_base_seed": POOL_SEED, "sampling": "temperature 1, top-p 1",
               "teacher": role_record("target"), "tokenizer_check": tokcheck, **peak_memory(),
               "provenance": provenance({"task": "task3_teacher_pool"})}
    write_json(rdir / "summary.json", summary)
    partial.unlink(missing_ok=True)
    print("teacher pool", summary["teacher_scored_tokens"], round(summary["teacher_generation_seconds"], 1), "s")


# ---------------------------------------------------------------- training


@torch.no_grad()
def teacher_logprobs(teacher, prompt_ids, response, cuda):
    """FP32 log p_T(. | h) at every response prefix h: [len(response), V]."""
    dev = next(teacher.parameters()).device
    ids = torch.tensor([prompt_ids + response[:-1]], device=dev)
    with amp(cuda):
        logits = teacher(input_ids=ids, logits_to_keep=len(response)).logits[0]
    return F.log_softmax(logits.float(), dim=-1)


def forward_kl(t_logp, s_logits):
    """Per-position KL(p_T || q_phi) = sum_x p_T(x) (log p_T(x) - log q_phi(x)), FP32, full vocabulary."""
    s_logp = F.log_softmax(s_logits.float(), dim=-1)
    return (t_logp.exp() * (t_logp - s_logp)).sum(-1)


def make_student(seed, dev):
    """Fresh original student + LoRA adapters (peft default init: A Kaiming-uniform from `seed`, B = 0)."""
    from peft import LoraConfig, get_peft_model
    base = freeze(load_role("draft", dev))
    base_params = count_params(base)
    seed_all(seed)
    student = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", bias="none", **LORA))
    for p in student.parameters():
        if p.requires_grad:
            p.data = p.data.float()                     # FP32 adapters (peft already upcasts; made explicit)
    return student, base_params


def train(method, seed, quick=False):
    res_dir, out_dir = out_dirs(quick)
    name = f"{method}_s{seed}"
    rdir, adir = res_dir / "distill" / name, out_dir / name
    if (rdir / "summary.json").exists():
        print("skip", name, "(done)")
        return
    quota = QUICK_QUOTA if quick else QUOTA
    total = sum(quota.values())
    dev = device()
    cuda = dev.type == "cuda"
    tok = load_tok("target")
    tokcheck = check_tokenizers(tok, load_tok("draft"))
    eos = eos_ids(tok)
    pool = pool_summary = None
    if method == "offpolicy":
        pool_file, pool_dir = pool_paths(quick)
        if not (pool_dir / "summary.json").exists():
            raise SystemExit("teacher pool missing: run `python -m task3_specdec.distill --build-pool` first")
        pool, pool_summary = read_rows(pool_file), read_json(pool_dir / "summary.json")
    reset_peak()
    t_start = time.time()
    teacher = freeze(load_role("target", dev))
    student, base_params = make_student(seed, dev)
    params = [p for p in student.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=WEIGHT_DECAY)
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    sw = Stopwatch()
    sched = Schedule(train_pool())
    consumed = {c: 0 for c in quota}
    done = open_tokens = 0
    open_kl = 0.0
    curve, presentations, pool_i = [], [], 0

    def optimizer_update(n_tokens):
        scaler.unscale_(opt)
        gnorm = float(torch.nn.utils.clip_grad_norm_(params, CLIP_NORM))
        scale = scaler.get_scale() if cuda else 1.0
        if cuda:
            scaler.step(opt)                            # skipped internally if any gradient is inf/nan
            scaler.update()
            skipped = scaler.get_scale() < scale
        else:
            skipped = not torch.isfinite(torch.tensor(gnorm)).item()
            if not skipped:
                opt.step()
        opt.zero_grad(set_to_none=True)
        curve.append({"update": len(curve) + 1, "tokens": done, "math_tokens": consumed["math"],
                      "short_tokens": consumed["short"], "update_tokens": n_tokens, "kl": open_kl / n_tokens,
                      "grad_norm_preclip": gnorm, "skipped": bool(skipped), "loss_scale": scale,
                      "lr": opt.param_groups[0]["lr"], "elapsed_s": time.time() - t_start})

    while done < total:
        if method == "offpolicy":
            rec = pool[pool_i % len(pool)]
            pool_i += 1
            cat = rec["category"]
            left = quota[cat] - consumed[cat]
            if left <= 0:
                continue
            row = {"id": rec["source_id"], "prompt": rec["prompt"]}
            response, termination = rec["response_ids"][:left], rec["termination"]
            meta = {"pool_index": rec["pool_index"], "draw": rec["draw"], "rollout_seed": rec["rollout_seed"]}
        else:
            cat = next_category(consumed, quota)
            k, row = sched.next(cat)
            left = quota[cat] - consumed[cat]
            r_seed = rollout_seed(seed, cat, k)
            sync()
            t0 = time.perf_counter()
            with sw("student_rollout"):
                response, termination = _generate(student, tok, row, cat, left, r_seed, eos, cuda)
            meta = {"draw": k, "rollout_seed": r_seed, "rollout_seconds": time.perf_counter() - t0,
                    "response_ids": response}
        if not response:
            continue
        prompt_ids = chat_ids(tok, row["prompt"])
        with sw("teacher_scoring"):
            t_logp = teacher_logprobs(teacher, prompt_ids, response, cuda)
        pos, segments = 0, 0
        while pos < len(response):
            n_update = min(UPDATE_TOKENS, total - (done - open_tokens))
            take = min(len(response) - pos, n_update - open_tokens)
            with sw("backward_update"):
                ids = torch.tensor([prompt_ids + response[:pos + take - 1]], device=dev)
                with amp(cuda):
                    s_logits = student(input_ids=ids, logits_to_keep=take).logits[0]
                kl = forward_kl(t_logp[pos:pos + take], s_logits)
                scaler.scale(kl.sum() / n_update).backward()
            open_kl += float(kl.detach().sum())
            open_tokens += take
            done += take
            consumed[cat] += take
            pos += take
            segments += 1
            if open_tokens == n_update:
                with sw("backward_update"):
                    optimizer_update(n_update)
                open_tokens, open_kl = 0, 0.0
        presentations.append({"index": len(presentations), "source_id": row["id"], "category": cat,
                              "termination": termination, "response_tokens": len(response),
                              "teacher_scored_tokens": len(response), "quota_truncated": termination == "quota",
                              "update_segments": segments, "cumulative_tokens": done, **meta})
        if len(presentations) % 50 == 0:
            print(f"{name}: {done}/{total} tokens, {len(curve)} updates, kl {curve[-1]['kl'] if curve else None}",
                  flush=True)
    train_seconds = time.time() - t_start
    student.save_pretrained(str(adir))
    write_rows(rdir / "per_example.jsonl.gz", presentations)
    write_rows(rdir / "curve.jsonl.gz", curve)
    timing = {k: sw.totals.get(k, 0.0) for k in ("teacher_scoring", "student_rollout", "backward_update")}
    timing["teacher_generation_pool"] = pool_summary["teacher_generation_seconds"] if pool_summary else 0.0
    timing["run_wall"] = train_seconds
    summary = {
        "method": method, "seed": seed, "quick": quick, "quota": quota, "teacher_scored_tokens": consumed,
        "optimizer_updates": len(curve), "skipped_updates": sum(c["skipped"] for c in curve),
        "presentations": len(presentations), "unique_prompts": len({p["source_id"] for p in presentations}),
        "quota_truncated_responses": sum(p["quota_truncated"] for p in presentations),
        "terminations": {t: sum(p["termination"] == t for p in presentations) for t in ("eos", "length", "quota")},
        "mean_response_tokens": {c: sum(p["response_tokens"] for p in presentations if p["category"] == c) /
                                 max(1, sum(p["category"] == c for p in presentations)) for c in quota},
        "final_kl": curve[-1]["kl"] if curve else None, "first_kl": curve[0]["kl"] if curve else None,
        "seconds": timing,
        "note_seconds": "teacher_generation_pool is the one shared off-policy pool (counted in each off-policy run's "
                        "total); adapter merging time is recorded by task3_specdec.merge",
        "params": {"student_backbone": base_params, "adapter_trainable": count_params(student, True),
                   "teacher": count_params(teacher)},
        "settings": {"update_tokens": UPDATE_TOKENS, "lr": LR, "lr_schedule": "constant", "weight_decay": WEIGHT_DECAY,
                     "clip_norm": CLIP_NORM, "lora": LORA, "precision": "fp16 backbone + fp32 adapters/optimizer, "
                     "fp16 autocast, dynamic loss scaling" if cuda else "fp32 (CPU smoke)", "caps": CAPS,
                     "schedule_seed": SCHEDULE_SEED, "objective": "forward KL(p_T || q_phi), full vocabulary, "
                     "mean over supervised tokens per update"},
        "adapter_dir": str(adir), "teacher": role_record("target"), "student": role_record("draft"),
        "tokenizer_check": tokcheck, **peak_memory(), "provenance": provenance({"task": "task3_distill"})}
    write_json(rdir / "summary.json", summary)
    print(name, "done:", summary["optimizer_updates"], "updates,", summary["skipped_updates"], "skipped, kl",
          summary["first_kl"], "->", summary["final_kl"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-pool", action="store_true")
    ap.add_argument("--method", choices=["offpolicy", "onpolicy"])
    ap.add_argument("--seed", type=int, choices=SEEDS)
    ap.add_argument("--quick", action="store_true", help=f"smoke: quotas {QUICK_QUOTA}, writes to *_smoke dirs")
    args = ap.parse_args()
    if args.build_pool:
        build_pool(args.quick)
    if args.method:
        for seed in ([args.seed] if args.seed else SEEDS):
            train(args.method, seed, args.quick)


if __name__ == "__main__":
    main()
