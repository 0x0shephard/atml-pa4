"""Shared quality evaluation: windowed perplexity and zero-shot HellaSwag (lm-evaluation-harness conventions)."""
from __future__ import annotations

import re

import torch
import torch.nn.functional as F

from common.io import DATA, read_jsonl

HELLASWAG_FORMAT = ("lm-eval-harness hellaswag v1.0: query = preprocess(activity_label + ': ' + ctx_a + ' ' + "
                    "ctx_b.capitalize()); continuation = ' ' + preprocess(ending); acc_norm divides the summed "
                    "continuation log-likelihood by len(preprocess(ending)) in characters")


SMOKE_LIMIT = None  # set by smoke runs to truncate every evaluation set


def load_windows(name):
    files = {"wikitext2": "wikitext2_test_windows_locked.jsonl.gz", "c4val": "c4_validation_windows_locked.jsonl.gz",
             "c4calib": "c4_calibration_locked.jsonl.gz", "c4dev": "c4_development_locked.jsonl.gz"}
    rows = read_jsonl(DATA / "public_locked" / files[name])
    return rows[:SMOKE_LIMIT] if SMOKE_LIMIT else rows


@torch.no_grad()
def window_nll(model, windows, batch_size=4):
    """Per-window summed NLL (nats) over its scored targets. Each window is independent; position 0 is never a target."""
    dev = next(model.parameters()).device
    out = []
    order = sorted(range(len(windows)), key=lambda i: -len(windows[i]["token_ids"]))
    results = {}
    for start in range(0, len(order), batch_size):
        batch = [windows[i] for i in order[start:start + batch_size]]
        length = max(len(w["token_ids"]) for w in batch)
        ids = torch.zeros(len(batch), length, dtype=torch.long)
        mask = torch.zeros(len(batch), length, dtype=torch.long)
        for row, w in enumerate(batch):
            ids[row, :len(w["token_ids"])] = torch.tensor(w["token_ids"])
            mask[row, :len(w["token_ids"])] = 1
        logits = model(input_ids=ids.to(dev), attention_mask=mask.to(dev)).logits
        for row, w in enumerate(batch):
            lo, hi = w.get("score_target_offsets", [1, len(w["token_ids"])])
            targets = ids[row, lo:hi].to(dev)
            nll = F.cross_entropy(logits[row, lo - 1:hi - 1].float(), targets, reduction="sum")
            results[order[start + row]] = (float(nll), hi - lo)
        del logits
    for i in range(len(windows)):
        out.append({"window": i, "source_row": windows[i].get("source_row"), "nll_sum": results[i][0],
                    "scored_tokens": results[i][1]})
    return out


def summarize_ppl(rows):
    import math
    n = sum(r["scored_tokens"] for r in rows)
    nll = sum(r["nll_sum"] for r in rows)
    return {"scored_tokens": n, "mean_nll": nll / n, "ppl": math.exp(nll / n), "windows": len(rows)}


def _preprocess(text):
    text = text.strip().replace(" [title]", ". ")
    text = re.sub("\\[.*?\\]", "", text)
    return text.replace("  ", " ")


def hellaswag_docs(limit=None):
    rows = read_jsonl(DATA / "public_locked" / "hellaswag_val_locked.jsonl.gz")
    rows.sort(key=lambda r: r["order"])
    if SMOKE_LIMIT:
        limit = min(limit or SMOKE_LIMIT, SMOKE_LIMIT)
    docs = []
    for r in rows[:limit]:
        ex = r["example"]
        ctx = ex["ctx_a"] + " " + ex["ctx_b"].capitalize()
        docs.append({"order": r["order"], "source_row_index": r["source_row_index"],
                     "query": _preprocess(ex["activity_label"] + ": " + ctx),
                     "choices": [_preprocess(e) for e in ex["endings"]], "label": int(ex["label"])})
    return docs


@torch.no_grad()
def hellaswag_scores(model, tok, docs, batch_size=16):
    """Per-example log-likelihoods of the four endings; acc and character-normalized acc_norm."""
    dev = next(model.parameters()).device
    requests = []
    for d_i, d in enumerate(docs):
        ctx_ids = tok(d["query"], add_special_tokens=False)["input_ids"]
        for c_i, choice in enumerate(d["choices"]):
            whole = tok(d["query"] + " " + choice, add_special_tokens=False)["input_ids"]
            requests.append((d_i, c_i, whole, len(whole) - len(whole[len(ctx_ids):])))
    lls = {}
    requests.sort(key=lambda r: -len(r[2]))
    for start in range(0, len(requests), batch_size):
        batch = requests[start:start + batch_size]
        length = max(len(r[2]) for r in batch)
        ids = torch.full((len(batch), length), tok.pad_token_id or 0, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for row, r in enumerate(batch):
            ids[row, :len(r[2])] = torch.tensor(r[2])
            mask[row, :len(r[2])] = 1
        logits = model(input_ids=ids.to(dev), attention_mask=mask.to(dev)).logits
        for row, (d_i, c_i, whole, ctx_len) in enumerate(batch):
            logp = F.log_softmax(logits[row, ctx_len - 1:len(whole) - 1].float(), dim=-1)
            target = torch.tensor(whole[ctx_len:], device=dev)
            lls[(d_i, c_i)] = float(logp.gather(-1, target[:, None]).sum())
        del logits
    rows = []
    for d_i, d in enumerate(docs):
        ll = [lls[(d_i, c)] for c in range(len(d["choices"]))]
        norm = [l / len(c) for l, c in zip(ll, d["choices"])]
        pred, pred_norm = max(range(4), key=ll.__getitem__), max(range(4), key=norm.__getitem__)
        rows.append({"order": d["order"], "label": d["label"], "loglik": ll, "pred": pred, "pred_norm": pred_norm,
                     "acc": int(pred == d["label"]), "acc_norm": int(pred_norm == d["label"])})
    return rows


def summarize_hellaswag(rows):
    n = len(rows)
    return {"n": n, "acc": sum(r["acc"] for r in rows) / n, "acc_norm": sum(r["acc_norm"] for r in rows) / n}


def evaluate_quality(model, tok, hellaswag_limit=None, ppl_batch=4, hs_batch=16):
    """Both perplexity suites + HellaSwag (full 2,000 or the first-512 diagnostic subset)."""
    out = {"per_example": {}}
    for name in ("wikitext2", "c4val"):
        rows = window_nll(model, load_windows(name), ppl_batch)
        out[name] = summarize_ppl(rows)
        out["per_example"][name] = rows
    docs = hellaswag_docs(hellaswag_limit)
    rows = hellaswag_scores(model, tok, docs, hs_batch)
    out["hellaswag"] = {**summarize_hellaswag(rows), "subset": "full2000" if hellaswag_limit is None else
                        f"first{hellaswag_limit}", "format": HELLASWAG_FORMAT}
    out["per_example"]["hellaswag"] = rows
    return out
