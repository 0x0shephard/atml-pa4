"""Step 5 inputs: our own prefix banks, following the course prefix_banks() conventions exactly.

Course convention (external/atml-pa4-datasets/scripts/setup_data.py): for test prompt j (60 GSM8K then 60 short-form)
sample one response of at most 192 new tokens at temperature 1 / top-p 1 with seed 6304 + 10007*j + offset; then, with
random.Random(f"PA4-banks-v1:6304:{prompt_id}:{bank}"), sample 8 positions from [1,16], 8 from [17,32], 16 from [33,64]
and 16 from [65,192] (only positions <= response length). Position p is 1-based: the saved prefix is the first p-1
response tokens and the evaluated distribution is the one for response token p.

Seed offsets: teacher 0 and original_draft 123 are the course's (provided file); ours are listed in SEED_OFFSET.
Our banks are sampled with OUR samplers (pure softmax, no repetition penalty). NOTE: the provided banks were produced by
HF generate(), which also applies the checkpoints' generation_config repetition_penalty=1.1 (the course call does not
override it), so the provided teacher bank is not an exact temperature-1 target sample. `target_own` (our target-only
sampler) is therefore the clean target-law control for `exact_spec_original_gamma4`.

python -m task3_specdec.banks --stage spec_bank       # exact_spec_original_gamma4 + target_own
python -m task3_specdec.banks --stage student_banks   # one own-policy bank per merged trained student
python -m task3_specdec.banks --stage metrics         # alignment metrics on every bank (align_metrics.py)
add --limit N for a smoke run (first N/2 math + first N/2 short prompts; writes to *_smoke dirs)
"""
from __future__ import annotations

import argparse
import random
import time

import torch

from common.io import write_json
from common.runtime import device, peak_memory, provenance, reset_peak
from task3_specdec.data import (chat_ids, check_tokenizers, eos_ids, file_sha256, load_merged, load_role, load_tok,
                                merged_dir, out_dirs, role_record, test_prompts, write_rows)
from task3_specdec.sampler import round_summary, speculative_generate, target_only_generate

BINS = ((1, 16, 8), (17, 32, 8), (33, 64, 16), (65, 192, 16))
BANK_NEW_TOKENS = 192
BANK_GAMMA = 4
RUNS = ("offpolicy_s6304", "offpolicy_s6305", "onpolicy_s6304", "onpolicy_s6305")
SEED_OFFSET = {"teacher": 0, "original_draft": 123, "exact_spec_original_gamma4": 456, "target_own": 789,
               **{f"student_{r}": 1001 + i for i, r in enumerate(RUNS)}}


def bank_seed(j, bank):
    return 6304 + 10007 * j + SEED_OFFSET[bank]


def bank_positions(prompt_id, bank, length):
    """Exactly the course rule for choosing saved positions from a response of `length` tokens."""
    rng = random.Random(f"PA4-banks-v1:6304:{prompt_id}:{bank}")
    positions = []
    for lo, hi, n in BINS:
        candidates = list(range(lo, min(hi, length) + 1))
        positions.extend(sorted(rng.sample(candidates, min(n, len(candidates)))))
    return positions


def bank_rows(row, bank, seq, seed, producer):
    return [{"prompt_id": row["id"], "domain": row["domain"], "workload": row["workload"], "bank": bank,
             "position": pos, "prompt": row["prompt"], "response_prefix_token_ids": seq[:pos - 1],
             "source_length": len(seq), "source_generation_seed": seed, "producer": producer}
            for pos in bank_positions(row["id"], bank, len(seq))]


def select_prompts(limit=None):
    """All 120 test prompts with their bank index j; a smoke limit keeps the first limit/2 of each domain."""
    prompts = list(enumerate(test_prompts()))
    if limit:
        prompts = [x for x in prompts if x[1]["domain"] == "math"][:limit // 2] + \
                  [x for x in prompts if x[1]["domain"] == "short"][:limit - limit // 2]
    return prompts


def bank_dir(bank, smoke):
    return out_dirs(smoke)[0] / "banks" / bank


def generate_bank(bank, sample_fn, producer, prompts, tok, smoke):
    """Sample one response per prompt with `sample_fn(prompt_ids, generator)` and save course-style prefix rows."""
    out = bank_dir(bank, smoke)
    if (out / "summary.json").exists():
        print("skip bank", bank, "(done)")
        return
    dev = device()
    rows, gens = [], []
    reset_peak()
    t0 = time.time()
    for j, row in prompts:
        seed = bank_seed(j, bank)
        g = sample_fn(chat_ids(tok, row["prompt"]), torch.Generator(device=dev).manual_seed(seed))
        rows.extend(bank_rows(row, bank, g.tokens, seed, producer))
        rec = {"prompt_id": row["id"], "j": j, "workload": row["workload"], "seed": seed, "tokens": g.tokens,
               "length": len(g.tokens), "stop_reason": g.stop_reason, "seconds": g.timing.get("total")}
        if g.rounds:
            rec.update(round_summary(g))
        gens.append(rec)
        if len(gens) % 20 == 0:
            print(bank, len(gens), "/", len(prompts), flush=True)
    write_rows(out / "bank.jsonl.gz", rows)
    write_rows(out / "per_example.jsonl.gz", gens)
    summary = {"bank": bank, "prompts": len(gens), "prefix_rows": len(rows), "producer": producer,
               "max_new_tokens": BANK_NEW_TOKENS, "sampling": "temperature 1, top-p 1, no logits processors",
               "seed_rule": f"6304 + 10007*j + {SEED_OFFSET[bank]}", "position_rule": "course prefix_banks()",
               "eos_rate": sum(g["stop_reason"] == "eos" for g in gens) / len(gens),
               "mean_length": sum(g["length"] for g in gens) / len(gens), "seconds": time.time() - t0,
               **peak_memory(), "provenance": provenance({"task": "task3_bank"})}
    if gens and "accepted" in gens[0]:
        summary["accept_per_examined"] = sum(g["accepted"] for g in gens) / sum(g["examined"] for g in gens)
    write_json(out / "summary.json", summary)
    print(bank, "done", summary["prefix_rows"], "rows", round(summary["seconds"], 1), "s")


def stage_spec_bank(limit=None):
    smoke = bool(limit)
    dev = device()
    tok = load_tok("target")
    tokcheck = check_tokenizers(tok, load_tok("draft"))
    eos = eos_ids(tok)
    target, draft = load_role("target", dev), load_role("draft", dev)
    prompts = select_prompts(limit)
    producer = {"target": role_record("target"), "draft": role_record("draft"), "gamma": BANK_GAMMA,
                "sampler": "task3_specdec.sampler.speculative_generate", "tokenizer_check": tokcheck["agree"]}
    generate_bank("exact_spec_original_gamma4",
                  lambda ids, gen: speculative_generate(target, draft, ids, BANK_GAMMA, BANK_NEW_TOKENS, eos, gen),
                  producer, prompts, tok, smoke)
    generate_bank("target_own", lambda ids, gen: target_only_generate(target, ids, BANK_NEW_TOKENS, eos, gen),
                  {"target": role_record("target"), "sampler": "task3_specdec.sampler.target_only_generate"},
                  prompts, tok, smoke)


def stage_student_banks(limit=None, runs=RUNS):
    smoke = bool(limit)
    dev = device()
    tok = load_tok("target")
    eos = eos_ids(tok)
    prompts = select_prompts(limit)
    for run in runs:
        path = merged_dir(run, smoke)
        if not (path / "config.json").exists():
            print("missing merged checkpoint for", run, "- run task3_specdec.merge first; skipping")
            continue
        model = load_merged(path, dev)
        producer = {"checkpoint": str(path), "merged_weights_sha256": file_sha256(path / "model.safetensors"),
                    "adapter_sha256": file_sha256(out_dirs(smoke)[1] / run / "adapter_model.safetensors"),
                    "sampler": "task3_specdec.sampler.target_only_generate"}
        generate_bank(f"student_{run}", lambda ids, gen: target_only_generate(model, ids, BANK_NEW_TOKENS, eos, gen),
                      producer, prompts, tok, smoke)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["spec_bank", "student_banks", "metrics"])
    ap.add_argument("--limit", type=int, help="smoke: number of prompts (writes to *_smoke dirs)")
    ap.add_argument("--runs", nargs="*", default=list(RUNS))
    args = ap.parse_args()
    if args.stage == "spec_bank":
        stage_spec_bank(args.limit)
    elif args.stage == "student_banks":
        stage_student_banks(args.limit, args.runs)
    else:
        from task3_specdec.align_metrics import run_metrics
        run_metrics(args.limit)


if __name__ == "__main__":
    main()
