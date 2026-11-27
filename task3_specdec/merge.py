"""Step 6 (part): merge each LoRA adapter into a fresh FP16 0.5B backbone and check the merge.

For every trained adapter outputs/task3/<method>_s<seed>/ a NEW original student is loaded, the adapter attached
(peft, FP32 adapter weights), next-token logits on a fixed prompt batch (4 GSM8K-train + 4 short-form-train
prompts, full sequences) recorded, the adapter merged into the FP16 weights with merge_and_unload() (timed: this is
the "adapter merging" training cost), the same logits recomputed and the numerical error reported (max/mean abs logit
difference, max prob difference, max KL(unmerged||merged), argmax agreement). The merged model is saved to
outputs/task3/merged/<method>_s<seed>/ (safetensors) and is the draft used by every later step.

Wrapper overhead: for one adapter (offpolicy_s6304 by default) the isolated draft step cost and a 24-prompt,
gamma=4, 64-token speculative run are timed with the merged checkpoint and with the unmerged peft wrapper (same seeds).
This is a separate diagnostic, not the primary speed comparison.

python -m task3_specdec.merge [--quick] [--wrapper-run offpolicy_s6304]
"""
from __future__ import annotations

import argparse
import time

import torch
import torch.nn.functional as F

from common.io import read_json, write_json
from common.runtime import device, provenance, sync
from task3_specdec.data import (chat_ids, eos_ids, file_sha256, load_merged, load_role, load_tok, merged_dir,
                                out_dirs, train_pool)
from task3_specdec.sampler import round_summary, speculative_generate

RUNS = ("offpolicy_s6304", "offpolicy_s6305", "onpolicy_s6304", "onpolicy_s6305")


def check_batch(tok):
    pool = train_pool()
    return [chat_ids(tok, r["prompt"]) for r in pool["math"][:4] + pool["short"][:4]]


@torch.no_grad()
def batch_logits(model, batch, keep=16):
    """Logits at the last `keep` positions of every prompt (FP32, CPU)."""
    dev = next(model.parameters()).device
    return [model(input_ids=torch.tensor([ids], device=dev), logits_to_keep=keep).logits[0].float().cpu()
            for ids in batch]


def compare(a_list, b_list):
    a, b = torch.cat(a_list), torch.cat(b_list)
    la, lb = F.log_softmax(a, -1), F.log_softmax(b, -1)
    return {"positions": a.shape[0], "max_abs_logit_diff": float((a - b).abs().max()),
            "mean_abs_logit_diff": float((a - b).abs().mean()),
            "max_abs_prob_diff": float((la.exp() - lb.exp()).abs().max()),
            "max_kl": float((la.exp() * (la - lb)).sum(-1).max()),
            "argmax_agreement": float((a.argmax(-1) == b.argmax(-1)).float().mean())}


def merge_one(run, tok, batch, smoke, dev):
    from peft import PeftModel
    adapter = out_dirs(smoke)[1] / run
    if not (adapter / "adapter_config.json").exists():
        print("no adapter for", run)
        return None
    base = load_role("draft", dev)
    base_logits = batch_logits(base, batch)
    model = PeftModel.from_pretrained(base, str(adapter)).eval()
    unmerged = batch_logits(model, batch)
    sync()
    t0 = time.perf_counter()
    merged = model.merge_and_unload()
    sync()
    merge_seconds = time.perf_counter() - t0
    merged_logits = batch_logits(merged, batch)
    dest = merged_dir(run, smoke)
    t0 = time.perf_counter()
    merged.save_pretrained(str(dest), safe_serialization=True)
    tok.save_pretrained(str(dest))
    save_seconds = time.perf_counter() - t0
    reloaded = batch_logits(load_merged(dest, dev), batch)
    return {"adapter_dir": str(adapter), "adapter_sha256": file_sha256(adapter / "adapter_model.safetensors"),
            "merged_dir": str(dest), "merged_sha256": file_sha256(dest / "model.safetensors"),
            "dtype": str(next(merged.parameters()).dtype), "merge_seconds": merge_seconds,
            "save_seconds": save_seconds, "merged_vs_unmerged": compare(unmerged, merged_logits),
            "reloaded_vs_merged": compare(merged_logits, reloaded),
            "adapter_effect_unmerged_vs_base": compare(base_logits, unmerged)}


def wrapper_overhead(run, tok, smoke, dev, n_prompts=24, gamma=4, cap=64):
    from peft import PeftModel
    from task3_specdec.spec_eval import prompt_seed, select, step_cost_ms
    target = load_role("target", dev)
    merged = load_merged(merged_dir(run, smoke), dev)
    wrapped = PeftModel.from_pretrained(load_role("draft", dev), str(out_dirs(smoke)[1] / run)).eval()
    eos = eos_ids(tok)
    prompts = [x for x in select() if x[1]["domain"] == "math"][:n_prompts]
    ctx = chat_ids(tok, prompts[0][1]["prompt"])
    out = {"run": run, "gamma": gamma, "cap": cap, "prompts": len(prompts),
           "isolated_step_ms": {"merged": step_cost_ms(merged, ctx, 1), "unmerged_wrapper": step_cost_ms(wrapped, ctx, 1),
                                "target": step_cost_ms(target, ctx, 1)}}
    for label, draft in (("merged", merged), ("unmerged_wrapper", wrapped), ("merged_repeat", merged)):
        rows = []
        for j, row in prompts:
            g = speculative_generate(target, draft, chat_ids(tok, row["prompt"]), gamma, cap, eos,
                                     torch.Generator(device=dev).manual_seed(prompt_seed(j, 0)))
            rows.append({**round_summary(g), "tokens": len(g.tokens), **g.timing})
        tok_n = sum(r["tokens"] for r in rows)
        out[label] = {"tokens_per_s": tok_n / sum(r["total"] for r in rows),
                      "draft_ms_per_pass": 1000 * sum(r["draft"] for r in rows) / sum(r["draft_passes"] for r in rows),
                      "accept_per_examined": sum(r["accepted"] for r in rows) / sum(r["examined"] for r in rows),
                      "output_tokens": tok_n}
    out["note"] = "merged_repeat is run after the wrapper to expose drift/order effects"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="smoke: use *_smoke dirs")
    ap.add_argument("--runs", nargs="*", default=list(RUNS))
    ap.add_argument("--wrapper-run", default="offpolicy_s6304")
    args = ap.parse_args()
    smoke = args.quick
    res = out_dirs(smoke)[0] / "merge"
    summary = read_json(res / "summary.json") if (res / "summary.json").exists() else {"adapters": {}}
    dev = device()
    tok = load_tok("target")
    batch = check_batch(tok)
    for run in args.runs:
        if run in summary["adapters"] and (merged_dir(run, smoke) / "config.json").exists():
            print("skip merge", run, "(done)")
            continue
        rec = merge_one(run, tok, batch, smoke, dev)
        if rec:
            summary["adapters"][run] = rec
            write_json(res / "summary.json", summary)
            print(run, "merged; max |dlogit| merged vs unmerged =", rec["merged_vs_unmerged"]["max_abs_logit_diff"])
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if args.wrapper_run in summary["adapters"] and "wrapper_overhead" not in summary:
        summary["wrapper_overhead"] = wrapper_overhead(args.wrapper_run, tok, smoke, dev,
                                                       n_prompts=2 if smoke else 24)
        w = summary["wrapper_overhead"]
        print("wrapper overhead: draft step ms", {k: round(v, 3) for k, v in w["isolated_step_ms"].items()})
    summary["check_batch"] = "4 GSM8K-train + 4 short-form-train chat prompts, last 16 positions each"
    summary["provenance"] = provenance({"task": "task3_merge"})
    write_json(res / "summary.json", summary)


if __name__ == "__main__":
    main()
