"""Task 2C runner: Qwen2.5-1.5B-Instruct FP16, SDPA, greedy decoding, 180 frozen retrieval prompts x 6 cache configs.

python -m task2_attention.kv.run                         # all prompts, all policies, C1 checks, then aggregate
python -m task2_attention.kv.run --shard 0/2             # half of the prompts (one GPU lane); --aggregate-only merges
python -m task2_attention.kv.run --bench-packing         # independent packed encode/decode benchmark (B 1/8, L 2k/4k)
python -m task2_attention.kv.run --limit 2 --tiny        # CPU smoke with a tiny random Qwen2 (real tokenizer + data)

Per prompt: (1) prefill the context tokens once with a full FP16 DynamicCache; (2) for each policy build the compressed
context cache from that same FP16 cache (see kv/cache.py); (3) generation pass: run the identical question suffix
with position_ids = absolute positions and cache_position = physical indices, then greedy decoding (max 16 new
tokens, stop at EOS); (4) teacher-forced pass: suffix + gold code tokens in one forward over a fresh copy of the
compressed cache -> reference-answer NLL (sum over the code tokens). The post-prefill next-token distribution (after
the last question token) is compared with FP16 by KL(P_fp16 || P_policy) in FP32; the teacher-forced KL is the mean of
that KL over the post-prefill position and every gold-code position of the teacher-forced pass. Quantized caches are dequantized to
FP16 before ordinary SDPA, so their allocated GPU memory is NOT reduced; bytes are serialized bytes.
C1 (per prompt, FP16): split prefill/decode logits vs one full forward, HF generate() vs our split decode, and a
keep-100% eviction path (index_select of every row + explicit positions) vs the reference.
Outputs results/task2/C/: partial/shard*.jsonl (resumable), rows.jsonl.gz, c1.jsonl.gz, summary.json,
qualitative/<id>.jsonl.gz (fixed set: every case id ending in -00), packing_bench.json.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch
from transformers import DynamicCache

from common.io import DATA, RESULTS, read_json, read_jsonl, write_json, write_jsonl
from common.runtime import peak_memory, provenance, reset_peak, seed_all, sync, timed
from common.stats import paired_bootstrap
from task2_attention.kv import cache as C
from task2_attention.kv import packing
from task2_attention.kv.prompts import build, extract_code

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
OUT = RESULTS / "task2" / "C"
MAX_NEW = 16
C1_LOGIT_TOL = 0.25   # max |logit| difference accepted between split and full FP16 forward paths
PAIRS = (("fp16_full", "evict_sink_recent"), ("fp16_full", "evict_qaware"), ("fp16_full", "int4_tokenwise"),
         ("fp16_full", "int4_kivi"), ("fp16_full", "hybrid_qaware_int2"), ("evict_sink_recent", "evict_qaware"),
         ("int4_tokenwise", "int4_kivi"), ("evict_qaware", "hybrid_qaware_int2"),
         ("int4_kivi", "hybrid_qaware_int2"), ("int4_kivi", "evict_qaware"))


# ----------------------------------------------------------------------------------------------- setup


def load(args):
    from common.models import load_model, load_tokenizer, model_record
    dev = torch.device(args.device) if args.device else (torch.device("cuda") if torch.cuda.is_available()
                                                         else torch.device("cpu"))
    tok = load_tokenizer("target")   # the chat template / tokenizer of the evaluated Instruct model
    if args.tiny:
        from transformers import Qwen2Config, Qwen2ForCausalLM
        seed_all()
        # head_dim must be a multiple of 64 for token-wise groups, so the tiny model uses head_dim 64
        cfg = Qwen2Config(num_hidden_layers=2, hidden_size=128, num_attention_heads=2, num_key_value_heads=1,
                          head_dim=64, intermediate_size=256, vocab_size=len(tok), max_position_embeddings=8192,
                          tie_word_embeddings=True, attn_implementation="sdpa")
        model = Qwen2ForCausalLM(cfg).to(dev, torch.float32 if dev.type == "cpu" else torch.float16).eval()
        model.requires_grad_(False)
        record = {"repo": "tiny random Qwen2 (smoke only)", "config": cfg.to_dict()}
        eos = [tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")]
    else:
        model = load_model(args.model, dev=dev)
        model.requires_grad_(False)
        record = model_record(args.model)
        eos = model.generation_config.eos_token_id
        eos = eos if isinstance(eos, list) else [eos]
    return model, tok, dev, record, eos


def fwd(model, ids, cache, abs_start, phys_start, keep):
    dev = next(model.parameters()).device
    n = len(ids)
    return model(input_ids=torch.tensor([ids], device=dev), past_key_values=cache, use_cache=True,
                 position_ids=torch.arange(abs_start, abs_start + n, device=dev)[None],
                 cache_position=torch.arange(phys_start, phys_start + n, device=dev), logits_to_keep=keep).logits


def now():
    sync()
    return time.perf_counter()


# ----------------------------------------------------------------------------------------------- passes


@torch.no_grad()
def run_passes(model, comp, P, eos, d, max_new=MAX_NEW, keep_all_logits=False):
    """Generation pass + teacher-forced pass over fresh copies of a compressed cache."""
    n_q = P["L_q"]
    out = {}
    # --- generation (greedy)
    cache = comp.new_cache()
    q = dict(comp.quant) if comp.quant else None
    t0 = now()
    logits = fwd(model, P["q_ids"], cache, comp.L_abs, comp.L_phys, n_q if keep_all_logits else 1)
    C.quantize_completed_groups(cache, q)
    t1 = now()
    post = logits[0, -1].float()
    steps = [post]
    gen = [int(post.argmax())]
    finite = bool(torch.isfinite(logits).all())
    while gen[-1] not in eos and len(gen) < max_new:
        k = len(gen) - 1
        lg = fwd(model, [gen[-1]], cache, comp.L_abs + n_q + k, comp.L_phys + n_q + k, 1)
        C.quantize_completed_groups(cache, q)
        finite &= bool(torch.isfinite(lg).all())
        steps.append(lg[0, -1].float())
        gen.append(int(lg[0, -1].argmax()))
    t2 = now()
    out.update(gen=gen, post_logits=post, step_logits=steps, suffix_logits=logits[0].float() if keep_all_logits else None,
               suffix_prefill_ms=(t1 - t0) * 1000, decode_ms=(t2 - t1) * 1000, decode_steps=len(gen) - 1,
               logits_finite=finite, live_bytes_end=C.live_bytes(cache, comp, d, q),
               decode_groups_quantized=q["decode_groups_quantized"] if q else 0)
    del cache
    # --- teacher-forced reference answer
    cache = comp.new_cache()
    ans = P["answer_ids"]
    t3 = now()
    lg = fwd(model, P["q_ids"] + ans, cache, comp.L_abs, comp.L_phys, len(ans) + 1)
    t4 = now()
    logp = torch.log_softmax(lg[0, :-1].float(), dim=-1)
    tok_nll = -logp[torch.arange(len(ans)), torch.tensor(ans, device=logp.device)]
    out.update(nll_sum=float(tok_nll.sum()), nll_tokens=tok_nll.tolist(), nll_pass_ms=(t4 - t3) * 1000,
               nll_logits_finite=bool(torch.isfinite(lg).all()), tf_logits=lg[0].float())
    del cache
    return out


def kl(p_logits, q_logits):
    lp, lq = torch.log_softmax(p_logits.float(), -1), torch.log_softmax(q_logits.float(), -1)
    return float((lp.exp() * (lp - lq)).sum())


def evidence_retention(kept, evidence, L):
    if kept is None:
        return {}
    ev = torch.tensor(evidence, device=kept[0].device)
    per_layer = [float(torch.isin(ev, k).float().mean()) for k in kept]
    in_all = torch.ones(len(evidence), dtype=torch.bool, device=ev.device)
    for k in kept:
        in_all &= torch.isin(ev, k)
    return {"evidence_fp16_retained_mean_layers": float(np.mean(per_layer)),
            "evidence_fp16_retained_min_layer": float(min(per_layer)),
            "evidence_fp16_retained_all_layers": float(in_all.float().mean())}


# ----------------------------------------------------------------------------------------------- one prompt


@torch.no_grad()
def process(model, tok, P, policies, eos, d, do_c1, qual):
    dev = next(model.parameters()).device
    L = P["L_ctx"]
    budget = packing.kv_budget_bytes(L, d["n_layers"], d["n_kv_heads"], d["head_dim"], 4)
    full_bytes = packing.kv_budget_bytes(L, d["n_layers"], d["n_kv_heads"], d["head_dim"], 16)
    reset_peak()
    base_mem = torch.cuda.memory_allocated() / 2**20 if dev.type == "cuda" else None
    t0 = now()
    ctx_cache = DynamicCache()
    model(input_ids=torch.tensor([P["ctx_ids"]], device=dev), past_key_values=ctx_cache, use_cache=True,
          logits_to_keep=1)
    prefill_ms = (now() - t0) * 1000
    prefill_mem = peak_memory()
    K, V = C.snapshot(ctx_cache)
    common = {"id": P["id"], "target_tokens": P["target_tokens"], "position": P["position"],
              "distractors": P["distractors"], "L_ctx": L, "L_q": P["L_q"], "L_total": P["L_total"],
              "n_evidence_tokens": len(P["evidence_tokens"]), "code": P["code"], "budget_bytes": budget,
              "fp16_context_bytes": full_bytes, "prefill_ms": prefill_ms, "prefill_peak": prefill_mem,
              "model_baseline_allocated_mb": base_mem}
    scores, scoring_ms = None, None
    if any(p in ("evict_qaware", "hybrid_qaware_int2") for p in policies):
        reset_peak()
        t = now()
        scores = C.question_scores(model, ctx_cache, P["q_ids"], L)
        scoring_ms = (now() - t) * 1000
        scoring_peak = peak_memory()
    rows, results, comps = [], {}, {}
    order = ["fp16_full"] + [p for p in policies if p != "fp16_full"]
    for pol in order:
        reset_peak()
        t = now()
        if pol == "fp16_full":
            comp = C.build_fp16(K, V, L)
        elif pol.startswith("evict"):
            comp = C.build_eviction(pol, K, V, L, budget, d, scores)
        elif pol in C.QUANT:
            comp = C.build_quant(pol, K, V, L, d)
        else:
            comp = C.build_hybrid(K, V, L, budget, d, scores)
        build_ms = (now() - t) * 1000
        r = run_passes(model, comp, P, eos, d, keep_all_logits=(pol == "fp16_full" and do_c1))
        mem = peak_memory()
        results[pol] = r
        comps[pol] = comp
        text = tok.decode(r["gen"], skip_special_tokens=True)
        pred = extract_code(text)
        uses_scores = pol in ("evict_qaware", "hybrid_qaware_int2")
        row = {**common, "policy": pol, "generated_text": text, "gen_ids": r["gen"], "n_generated": len(r["gen"]),
               "stopped_eos": r["gen"][-1] in eos, "pred_code": pred, "exact": pred == P["code"],
               "nll_sum": r["nll_sum"], "nll_tokens": r["nll_tokens"], "nll_mean": r["nll_sum"] / len(P["answer_ids"]),
               "kl_post_prefill_from_fp16": kl(results["fp16_full"]["post_logits"], r["post_logits"]),
               "kl_teacher_forced_mean_from_fp16": float(np.mean([kl(a, b) for a, b in zip(
                   results["fp16_full"]["tf_logits"], r["tf_logits"])])),
               "post_prefill_argmax_matches_fp16": int(r["post_logits"].argmax()) ==
                                                   int(results["fp16_full"]["post_logits"].argmax()),
               "logits_finite": r["logits_finite"] and r["nll_logits_finite"],
               "context_bytes": comp.context_bytes, "byte_parts": comp.byte_parts,
               "frac_of_fp16_bytes": comp.context_bytes / full_bytes, "frac_of_budget": comp.context_bytes / budget,
               "within_budget": comp.context_bytes <= budget or pol == "fp16_full",
               "live_bytes_end": r["live_bytes_end"], "decode_component_bytes": r["live_bytes_end"] - comp.context_bytes,
               "decode_groups_quantized": r["decode_groups_quantized"],
               "N_fp16": comp.info.get("N_fp16", L if pol == "fp16_full" else None),
               "L_phys": comp.L_phys,
               "scoring_ms": scoring_ms if uses_scores else 0.0, "build_ms": build_ms,
               "compress_ms": build_ms + (scoring_ms if uses_scores else 0.0),
               "select_ms": comp.info.get("select_ms"), "pack_ms": comp.info.get("pack_ms"),
               "unpack_ms": comp.info.get("unpack_ms"), "suffix_prefill_ms": r["suffix_prefill_ms"],
               "decode_ms": r["decode_ms"], "decode_steps": r["decode_steps"],
               "decode_ms_per_step": r["decode_ms"] / r["decode_steps"] if r["decode_steps"] else None,
               "nll_pass_ms": r["nll_pass_ms"], "peak": mem,
               "scoring_peak": scoring_peak if uses_scores else None, "recon": comp.info.get("recon"),
               **evidence_retention(comp.kept, P["evidence_tokens"], L)}
        if pol == "fp16_full":
            row.update(evidence_fp16_retained_mean_layers=1.0, evidence_fp16_retained_min_layer=1.0,
                       evidence_fp16_retained_all_layers=1.0)
        if pol in C.QUANT:
            row["evidence_retained_any_precision"] = 1.0
            if pol == "int4_kivi":
                row["budget_verified_by_packing"] = comp.context_bytes == budget
        rows.append(row)
        if pol != "fp16_full":
            del comp.keys, comp.values
    ref_exact = rows[0]["exact"]
    for row in rows:
        row["ref_exact"] = ref_exact
    c1 = c1_checks(model, P, K, V, L, eos, d, results["fp16_full"]) if do_c1 else None
    if qual:
        qrow = {"id": P["id"], "question_text": P["question_text"], "evidence_tokens": P["evidence_tokens"],
                "evidence_text": tok.decode([P["ids"][i] for i in P["evidence_tokens"]]), "L_ctx": L,
                "generations": {r["policy"]: r["generated_text"] for r in rows},
                "selections": {pol: [k.tolist() for k in comps[pol].kept] if comps[pol].kept is not None else None
                               for pol in comps},
                "question_scores_per_layer": [s.tolist() for s in scores] if scores is not None else None}
        if qrow["selections"].get("evict_sink_recent"):
            qrow["selections"]["evict_sink_recent"] = qrow["selections"]["evict_sink_recent"][:1]  # shared
        write_jsonl(qual / f"{P['id']}.jsonl.gz", [qrow])
    del ctx_cache, K, V, comps
    return rows, c1


def c1_checks(model, P, K, V, L, eos, d, ref):
    """Full-cache reference validation (C1)."""
    dev = next(model.parameters()).device
    gen = ref["gen"]
    n_q = P["L_q"]
    # (a) one full forward over context + question + generated tokens vs the split prefill/suffix/decode logits
    ids = P["ctx_ids"] + P["q_ids"] + gen[:-1]
    full = model(input_ids=torch.tensor([ids], device=dev), use_cache=False,
                 logits_to_keep=n_q + len(gen) - 1).logits[0].float()
    split = torch.cat([ref["suffix_logits"], torch.stack(ref["step_logits"][1:])]) if len(gen) > 1 \
        else ref["suffix_logits"]
    diff = (full - split).abs()
    # (b) ordinary HF generation
    hf = model.generate(torch.tensor([P["ids"]], device=dev), attention_mask=torch.ones(1, len(P["ids"]), device=dev,
                                                                                         dtype=torch.long),
                        do_sample=False, max_new_tokens=MAX_NEW, eos_token_id=eos, pad_token_id=eos[0],
                        temperature=None, top_p=None, top_k=None)[0, len(P["ids"]):].tolist()
    # (c) 100% retention through the eviction code path (gather every row, explicit absolute positions)
    keep = [torch.arange(L, device=dev)] * len(K)
    comp = C.Compressed("keep_all", [k.index_select(2, p) for k, p in zip(K, keep)],
                        [v.index_select(2, p) for v, p in zip(V, keep)], L, L, 0, {}, kept=keep)
    ka = run_passes(model, comp, P, eos, d)
    return {"id": P["id"], "L_ctx": L, "L_q": n_q,
            "split_vs_full_max_abs_logit_diff": float(diff.max()),
            "split_vs_full_post_prefill_max_abs_logit_diff": float(diff[n_q - 1].max()),
            "split_vs_full_argmax_agree": float((full.argmax(-1) == split.argmax(-1)).float().mean()),
            "split_vs_full_within_tol": float(diff.max()) <= C1_LOGIT_TOL, "tolerance": C1_LOGIT_TOL,
            "hf_generate_ids": hf, "split_decode_ids": gen, "hf_generate_match": hf[:len(gen)] == gen,
            "keep_all_ids": ka["gen"], "keep_all_match": ka["gen"] == gen,
            "keep_all_post_prefill_max_abs_logit_diff": float((ka["post_logits"] - ref["post_logits"]).abs().max()),
            "keep_all_nll_diff": ka["nll_sum"] - ref["nll_sum"],
            "reference_logits_finite": bool(torch.isfinite(full).all()) and ref["logits_finite"]}


# ----------------------------------------------------------------------------------------------- aggregation


def _summ(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if not xs:
        return None
    return {"mean": float(np.mean(xs)), "median": float(np.median(xs)), "min": float(np.min(xs)),
            "max": float(np.max(xs)), "n": len(xs)}


def aggregate(out, record=None):
    rows, c1 = {}, {}
    for f in sorted((out / "partial").glob("*.jsonl")):
        for line in f.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("kind") == "c1":
                c1[r["id"]] = r
            elif r.get("kind") == "row":
                rows[(r["id"], r["policy"])] = r
    rows = sorted(rows.values(), key=lambda r: (r["id"], C.POLICIES.index(r["policy"])))
    write_jsonl(out / "rows.jsonl.gz", rows)
    write_jsonl(out / "c1.jsonl.gz", list(c1.values()))
    by_pol = {}
    for r in rows:
        by_pol.setdefault(r["policy"], []).append(r)
    policies = {}
    for pol, rs in by_pol.items():
        cond = [r for r in rs if r["ref_exact"]]
        policies[pol] = {
            "n_prompts": len(rs), "exact_match": float(np.mean([r["exact"] for r in rs])),
            "exact_match_given_ref_correct": float(np.mean([r["exact"] for r in cond])) if cond else None,
            "n_ref_correct": len(cond), "nll_sum": _summ([r["nll_sum"] for r in rs]),
            "kl_post_prefill": _summ([r["kl_post_prefill_from_fp16"] for r in rs]),
            "kl_teacher_forced_mean": _summ([r["kl_teacher_forced_mean_from_fp16"] for r in rs]),
            "post_prefill_argmax_matches_fp16": float(np.mean([r["post_prefill_argmax_matches_fp16"] for r in rs])),
            "evidence_fp16_retained_mean_layers": _summ([r.get("evidence_fp16_retained_mean_layers") for r in rs]),
            "evidence_fp16_retained_all_layers": _summ([r.get("evidence_fp16_retained_all_layers") for r in rs]),
            "context_bytes": _summ([r["context_bytes"] for r in rs]),
            "frac_of_fp16_bytes": _summ([r["frac_of_fp16_bytes"] for r in rs]),
            "frac_of_budget": _summ([r["frac_of_budget"] for r in rs]),
            "all_within_budget": all(r["within_budget"] for r in rs),
            "decode_component_bytes": _summ([r["decode_component_bytes"] for r in rs]),
            "live_bytes_end": _summ([r["live_bytes_end"] for r in rs]),
            "N_fp16": _summ([r["N_fp16"] for r in rs]),
            "all_logits_finite": all(r["logits_finite"] for r in rs),
            "recon_k_rel_err": _summ([(r.get("recon") or {}).get("k_rel_err") for r in rs]),
            "recon_v_rel_err": _summ([(r.get("recon") or {}).get("v_rel_err") for r in rs]),
            "timing_ms": {k: _summ([r.get(k) for r in rs]) for k in
                          ("prefill_ms", "scoring_ms", "build_ms", "compress_ms", "select_ms", "pack_ms", "unpack_ms",
                           "suffix_prefill_ms", "decode_ms", "decode_ms_per_step", "nll_pass_ms")},
            "peak_allocated_mb": _summ([r["peak"]["peak_allocated_mb"] for r in rs]),
            "prefill_peak_allocated_mb": _summ([r["prefill_peak"]["peak_allocated_mb"] for r in rs]),
            "by_length": _breakdown(rs, ("target_tokens",)), "by_position": _breakdown(rs, ("position",)),
            "by_distractors": _breakdown(rs, ("distractors",)),
            "by_cell": _breakdown(rs, ("target_tokens", "position", "distractors"))}
    lookup = {(r["id"], r["policy"]): r for r in rows}
    ids = sorted({r["id"] for r in rows})
    boot = []
    for a, b in PAIRS:
        common = [i for i in ids if (i, a) in lookup and (i, b) in lookup]
        if len(common) < 2:
            continue
        for metric in ("exact", "nll_sum", "kl_post_prefill_from_fp16", "kl_teacher_forced_mean_from_fp16"):
            if metric.startswith("kl") and a == "fp16_full":
                continue
            res = paired_bootstrap([float(lookup[(i, a)][metric]) for i in common],
                                   [float(lookup[(i, b)][metric]) for i in common], n_resamples=2000)
            boot.append({"a": a, "b": b, "metric": metric, "diff_is": "b - a", **res})
    c1s = list(c1.values())
    c1_summary = None
    if c1s:
        c1_summary = {"n": len(c1s), "hf_generate_match_rate": float(np.mean([r["hf_generate_match"] for r in c1s])),
                      "keep_all_match_rate": float(np.mean([r["keep_all_match"] for r in c1s])),
                      "split_vs_full_within_tol_rate": float(np.mean([r["split_vs_full_within_tol"] for r in c1s])),
                      "split_vs_full_max_abs_logit_diff": _summ([r["split_vs_full_max_abs_logit_diff"] for r in c1s]),
                      "keep_all_post_prefill_max_abs_logit_diff":
                          _summ([r["keep_all_post_prefill_max_abs_logit_diff"] for r in c1s]),
                      "all_reference_logits_finite": all(r["reference_logits_finite"] for r in c1s),
                      "tolerance": C1_LOGIT_TOL}
    summary = {"policies": policies, "paired_bootstrap": boot, "c1": c1_summary, "n_prompts": len(ids),
               "conventions": {"budget": "M_4(L_ctx): actual INT4 channel-wise-K/token-wise-V serialized bytes of the "
                                         "pre-question context cache (verified by packing)",
                               "group": 64, "metadata": "FP16 scale + FP16 offset (group min) per group",
                               "rounding": "round-half-to-even of (x - offset) / scale, clamp to [0, 2^b - 1]",
                               "fp16_trailing": "L mod 64 trailing tokens FP16 for K and V in both layouts",
                               "decode_tokens": "question suffix + generated tokens FP16; C3 layouts quantize later "
                                                "complete 64-token groups; eviction/hybrid keep them FP16",
                               "indices": "int32 per FP16-selected position: once (sink+recent, shared) or per layer",
                               "dequantized_before_sdpa": True, "max_new_tokens": MAX_NEW,
                               "answer_extractor": "first standalone 5-digit run (regex (?<!\\d)(\\d{5})(?!\\d))",
                               "question_scores": "sum over query heads and question positions of FP32 softmax "
                                                  "attention (causal over context+question keys) per layer"},
               "packing_bench": read_json(out / "packing_bench.json") if (out / "packing_bench.json").exists() else None,
               "model": record, "provenance": provenance({"task": "2C"})}
    write_json(out / "summary.json", summary)
    print("aggregated", len(rows), "rows over", len(ids), "prompts ->", out / "summary.json")
    return summary


def _breakdown(rs, keys):
    groups = {}
    for r in rs:
        groups.setdefault("|".join(str(r[k]) for k in keys), []).append(r)
    return {g: {"n": len(v), "exact_match": float(np.mean([r["exact"] for r in v])),
                "nll_sum_mean": float(np.mean([r["nll_sum"] for r in v])),
                "kl_mean": float(np.mean([r["kl_post_prefill_from_fp16"] for r in v]))} for g, v in sorted(groups.items())}


# ----------------------------------------------------------------------------------------------- packing bench


@torch.no_grad()
def bench_packing(model, d, out, quick=False):
    """Packed-cache encode/decode overhead at batch 1 and 8 for both context lengths (random FP16 K/V)."""
    dev = next(model.parameters()).device
    repeats, warmup = (2, 1) if quick else (10, 3)
    lengths = (128, 192) if quick else (2048, 4096)
    rows = []
    for B in (1, 8):
        for L in lengths:
            g = torch.Generator(device="cpu").manual_seed(6304 + B + L)
            shape = (B, d["n_kv_heads"], L, d["head_dim"])
            dtype = next(model.parameters()).dtype
            K = [torch.randn(shape, generator=g).to(dev, dtype) for _ in range(d["n_layers"])]
            V = [torch.randn(shape, generator=g).to(dev, dtype) for _ in range(d["n_layers"])]
            tok = torch.full((B, 1), 100, device=dev, dtype=torch.long)

            def decode_step(Ks, Vs):
                cache = DynamicCache(ddp_cache_data=list(zip(Ks, Vs)))
                return model(input_ids=tok, past_key_values=cache, use_cache=True,
                             position_ids=torch.full((B, 1), L, device=dev),
                             cache_position=torch.tensor([L], device=dev), logits_to_keep=1).logits
            reset_peak()
            fp16_step = timed(lambda: decode_step(K, V), repeats=repeats, warmup=warmup)
            row_fp16 = {"B": B, "L": L, "layout": "fp16", "decode_step": fp16_step, "peak": peak_memory(),
                        "serialized_bytes": sum(2 * (k.numel() + v.numel()) for k, v in zip(K, V))}
            rows.append(row_fp16)
            for name, bits, kl_ in (("int4_tokenwise", 4, "token"), ("int4_kivi", 4, "channel"),
                                    ("int2_kivi", 2, "channel")):
                enc = lambda: [(packing.pack(k, bits, kl_), packing.pack(v, bits, "token")) for k, v in zip(K, V)]
                reset_peak()
                t_pack = timed(enc, repeats=repeats, warmup=warmup)
                packed = enc()
                dec = lambda: ([packing.unpack(pk) for pk, _ in packed], [packing.unpack(pv) for _, pv in packed])
                t_unpack = timed(dec, repeats=repeats, warmup=warmup)
                step = timed(lambda: decode_step(*dec()), repeats=repeats, warmup=warmup)
                nbytes = sum(pk.nbytes() + pv.nbytes() for pk, pv in packed)
                rows.append({"B": B, "L": L, "layout": name, "bits": bits, "pack": t_pack, "unpack_dequant": t_unpack,
                             "decode_step_with_unpack": step, "decode_step_fp16_same_shape": fp16_step,
                             "serialized_bytes": nbytes,
                             "formula_bytes": packing.kv_budget_bytes(L, d["n_layers"], d["n_kv_heads"], d["head_dim"],
                                                                      bits, batch=B),
                             "peak": peak_memory()})
                print(f"pack bench B={B} L={L} {name}: pack {t_pack['median_ms']:.2f} ms, unpack "
                      f"{t_unpack['median_ms']:.2f} ms, step {step['median_ms']:.2f} vs fp16 {fp16_step['median_ms']:.2f}",
                      flush=True)
                del packed
            del K, V
            if dev.type == "cuda":
                torch.cuda.empty_cache()
    write_json(out / "packing_bench.json", {
        "rows": rows, "repeats": repeats, "warmup": warmup, "unit": "ms", "random_kv": "standard normal FP16",
        "decode_step": "build DynamicCache from per-layer tensors (copy) + one-token forward; 'with_unpack' first "
                       "unpacks + dequantizes every layer to FP16", "provenance": provenance({"task": "2C-pack"})})


# ----------------------------------------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, help="smoke: N evenly spaced prompts")
    ap.add_argument("--policies", nargs="*", default=list(C.POLICIES), choices=list(C.POLICIES))
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--no-c1", action="store_true")
    ap.add_argument("--tiny", action="store_true", help="tiny random Qwen2 config (smoke without the 1.5B weights)")
    ap.add_argument("--device")
    ap.add_argument("--model", default="target", choices=["target", "base"],
                    help="'base' (same architecture, no chat tuning) is only for local smoke runs")
    ap.add_argument("--bench-packing", action="store_true")
    ap.add_argument("--aggregate-only", action="store_true")
    args = ap.parse_args()
    smoke = args.limit is not None or args.tiny or args.model != "target"
    out = OUT / ("smoke" if smoke else "")
    if args.aggregate_only:
        aggregate(out)
        return
    model, tok, dev, record, eos = load(args)
    d = C.dims(model)
    print("model dims", d, "device", dev, flush=True)
    if args.bench_packing:
        bench_packing(model, d, out, quick=smoke)
        return
    cases = read_jsonl(DATA / "kv_retrieval" / "kv_retrieval_cases.jsonl.gz")
    if args.limit:
        step = max(1, len(cases) // args.limit)
        cases = cases[::step][:args.limit]
    i, n = map(int, args.shard.split("/"))
    cases = cases[i::n]
    part = out / "partial" / f"shard{i}of{n}.jsonl"
    part.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if part.exists():
        for line in part.read_text().splitlines():
            r = json.loads(line)
            done.setdefault(r["id"], set()).add(r.get("policy", "c1"))
    qual = out / "qualitative"
    qual.mkdir(parents=True, exist_ok=True)
    if any(not set(args.policies) | {"fp16_full", "c1"} <= done.get(c["id"], set()) for c in cases):
        # warm-up: one untimed pass over the first prompt so one-time kernel/cuBLAS/allocator setup is not billed
        # to the first measured prompt (its rows are discarded)
        t = time.time()
        process(model, tok, build(cases[0], tok), args.policies, eos, d, False, None)
        print(f"warm-up prompt done in {time.time() - t:.1f}s", flush=True)
    t_start = time.time()
    for ci, case in enumerate(cases):
        need = set(args.policies) | ({"fp16_full"}) | (set() if args.no_c1 else {"c1"})
        if need <= done.get(case["id"], set()):
            continue
        P = build(case, tok)
        seed_all()
        rows, c1 = process(model, tok, P, args.policies, eos, d, not args.no_c1, qual if case["id"].endswith("-00")
                           else None)
        with open(part, "a") as f:
            for r in rows:
                f.write(json.dumps({"kind": "row", **r}, default=float) + "\n")
            if c1:
                f.write(json.dumps({"kind": "c1", "policy": "c1", **c1}, default=float) + "\n")
        acc = {r["policy"]: int(r["exact"]) for r in rows}
        print(f"[{ci + 1}/{len(cases)}] {P['id']} L_ctx={P['L_ctx']} L_q={P['L_q']} exact={acc} "
              f"c1_hf={c1 and c1['hf_generate_match']} ({time.time() - t_start:.0f}s)", flush=True)
    aggregate(out, record)


if __name__ == "__main__":
    main()
