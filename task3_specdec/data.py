"""Task 3 shared data, prompt formatting, model roles and answer scoring.

Conventions (identical to the course prefix_banks() in external/atml-pa4-datasets/scripts/setup_data.py):
  * a prompt is ONE user message rendered with the target tokenizer's chat template and
    add_generation_prompt=True (Qwen2.5 inserts its default system message; no "thinking" mode exists);
  * GSM8K prompts are the raw question; short-form prompts are the `input` field;
  * test prompt order is the 60 GSM8K test questions (manifest order) followed by the 60 short-form test rows,
    and the index j in that list is the one used by the bank seeds 6304 + 10007 * j;
  * generation stops at either Qwen end token, <|im_end|> (151645) or <|endoftext|> (151643)
    (the eos_token_id list of both models' generation_config.json); the EOS token is part of the response.

Smoke modes: TASK3_TINY=1 replaces both models with tiny random Qwen2 networks (real tokenizer, CPU friendly);
any smoke run (TASK3_TINY or --quick/--limit) writes under results/task3_smoke and outputs/task3_smoke so it can
never be mistaken for, or make a resumable run skip, a real result.
"""
from __future__ import annotations

import gzip
import json
import os
import re
from pathlib import Path

import torch

from common.io import DATA, OUTPUTS, RESULTS, _clean, read_jsonl
from common.runtime import device

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")   # provenance() forks `git`; silence the HF warning

EOS_TOKENS = ("<|im_end|>", "<|endoftext|>")
MATH_CAP, SHORT_CAP = 192, 32          # distillation response caps
QUALITY_MATH_CAP, QUALITY_SHORT_CAP = 512, 32
TOKENIZER_CHECK_PROMPTS = ("Example 123", "Hello there", "A complicated example with 𝜋",
                           "Natalia sold clips to 48 of her friends in April. How many clips?",
                           "Read this report date: May 25, 2020. Return only the month.")


def tiny_mode() -> bool:
    return os.environ.get("TASK3_TINY", "0").lower() in {"1", "true", "yes"}


def out_dirs(smoke: bool = False):
    """(results_dir, outputs_dir) for Task 3; smoke runs are kept apart from real runs."""
    name = "task3_smoke" if (smoke or tiny_mode()) else "task3"
    return RESULTS / name, OUTPUTS / name


def write_rows(path, rows):
    """JSONL writer that really gzips *.gz files. (common.io.write_jsonl opens its temporary file by the ".tmp"
    suffix, so a "*.jsonl.gz" target ends up as plain text; this wrapper avoids that.)"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(tmp, "wt", encoding="utf8") as f:
        for row in rows:
            f.write(json.dumps(_clean(row), sort_keys=True, ensure_ascii=False) + "\n")
    tmp.replace(path)


def read_rows(path):
    """read_jsonl that also accepts plain-text files carrying a .gz name (written by common.io.write_jsonl)."""
    try:
        return read_jsonl(path)
    except gzip.BadGzipFile:
        with open(path, encoding="utf8") as f:
            return [json.loads(line) for line in f if line.strip()]


def merged_dir(run, smoke=False):
    """Merged FP16 checkpoint of a trained student, e.g. outputs/task3/merged/offpolicy_s6304."""
    return out_dirs(smoke)[1] / "merged" / run


def model_dtype():
    """FP16 on CUDA (T4 has no bf16); FP32 on CPU, where FP16 kernels are slow or missing."""
    return torch.float16 if torch.cuda.is_available() else torch.float32


# ---------------------------------------------------------------- models


def tiny_config(vocab_size=151936, init_range=0.2):
    from transformers import Qwen2Config
    return Qwen2Config(num_hidden_layers=2, hidden_size=64, num_attention_heads=4, num_key_value_heads=2,
                       intermediate_size=128, vocab_size=vocab_size, max_position_embeddings=4096,
                       tie_word_embeddings=True, initializer_range=init_range, attn_implementation="sdpa")


def tiny_model(seed: int, vocab_size=151936, init_range=0.2):
    """Deterministic tiny random Qwen2: the same seed always gives the same weights (so 'fresh backbones' match)."""
    from transformers import Qwen2ForCausalLM
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = Qwen2ForCausalLM(tiny_config(vocab_size, init_range))
    return model


def load_role(role: str, dev=None):
    """Frozen eval-mode model for role 'target' (1.5B) or 'draft' (original 0.5B student), pinned revisions."""
    dev = dev or device()
    if tiny_mode():
        model = tiny_model({"target": 1, "draft": 2}[role])
        return model.to(dev, model_dtype()).eval()
    from common.models import load_model
    return load_model(role, dtype=model_dtype(), dev=dev)


def load_merged(path, dev=None):
    """A merged FP16 draft checkpoint written by task3_specdec.merge."""
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(str(path), dtype=model_dtype(), attn_implementation="sdpa")
    return model.to(dev or device()).eval()


def role_record(role):
    if tiny_mode():
        return {"tiny_random_qwen2": True, "seed": {"target": 1, "draft": 2}[role]}
    from common.models import model_record
    return model_record(role)


def load_tok(role="target"):
    from common.models import load_tokenizer
    return load_tokenizer(role)


def freeze(model):
    for p in model.parameters():
        p.requires_grad_(False)
    return model.eval()


def count_params(model, trainable_only=False):
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


# ---------------------------------------------------------------- prompts


def chat_ids(tok, prompt: str) -> list[int]:
    """Token IDs of the common non-thinking chat prompt (user turn + assistant generation header)."""
    return tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True)


def eos_ids(tok) -> set[int]:
    ids = {tok.convert_tokens_to_ids(t) for t in EOS_TOKENS}
    return {i for i in ids if i is not None and i != tok.unk_token_id}


def check_tokenizers(tok_t, tok_d, prompts=TOKENIZER_CHECK_PROMPTS):
    """Target and draft must produce identical token IDs and identical chat-template prompts (else abort)."""
    rows = []
    for p in prompts:
        plain = tok_t.encode(p) == tok_d.encode(p)
        chat = chat_ids(tok_t, p) == chat_ids(tok_d, p)
        rows.append({"prompt": p, "plain_ids_equal": plain, "chat_ids_equal": chat})
    ok = all(r["plain_ids_equal"] and r["chat_ids_equal"] for r in rows) and eos_ids(tok_t) == eos_ids(tok_d)
    if not ok:
        raise RuntimeError(f"target/draft tokenizer or chat template mismatch: {rows}")
    return {"agree": ok, "checked": rows, "eos_ids": sorted(eos_ids(tok_t)),
            "example_chat_prompt": tok_t.decode(chat_ids(tok_t, prompts[0]))}


def gsm8k_gold(answer: str) -> str:
    return answer.split("####")[-1].strip().replace(",", "")


def load_gsm8k(split: str):
    rows = read_jsonl(DATA / "public_locked" / f"gsm8k_{split}_locked.jsonl.gz")
    rows.sort(key=lambda r: r["order"])
    prefix = "GSM8K-" if split == "test" else "GSM8K-train-"
    return [{"id": f"{prefix}{r['order']:04d}", "prompt": r["example"]["question"],
             "answer": gsm8k_gold(r["example"]["answer"]), "domain": "math", "workload": "math",
             "family": "gsm8k", "source_row_index": r["source_row_index"]} for r in rows]


def load_short(split: str):
    rows = read_jsonl(DATA / "short_form" / f"short_{split}.jsonl")
    return [{"id": r["id"], "prompt": r["input"], "answer": r["answer"], "domain": "short",
             "workload": {"train": "familiar", "familiar": "familiar", "shifted": "heldout"}[r["split"]],
             "family": r["family"], "split": r["split"]} for r in rows]


def train_pool():
    """The 800-prompt distillation pool: 500 GSM8K train questions + 300 short-form train rows."""
    return {"math": load_gsm8k("train"), "short": load_short("train")}


def test_prompts():
    """The 120 held-out prompts in bank order (index j matches the course bank seeds)."""
    return load_gsm8k("test") + load_short("test")


# ---------------------------------------------------------------- answer scoring

_NUM = re.compile(r"-?\$?\d[\d,]*(?:\.\d+)?")
MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December")


def _to_float(s):
    try:
        return float(s.replace(",", "").replace("$", "").rstrip("."))
    except (ValueError, AttributeError):
        return None


def extract_math_answer(text: str):
    """Final numeric answer: last \\boxed{...}, else text after '####', else after 'answer is', else last number."""
    boxed = re.findall(r"\\boxed\{([^{}]*)\}", text)
    for source in (boxed[-1] if boxed else None,
                   text.split("####")[-1] if "####" in text else None,
                   re.split(r"answer is", text, flags=re.I)[-1] if re.search(r"answer is", text, re.I) else None,
                   text):
        if source is None:
            continue
        nums = _NUM.findall(source)
        if nums:
            return nums[-1].replace(",", "").replace("$", "")
    return None


def math_correct(text: str, gold: str):
    pred = extract_math_answer(text)
    pv, gv = _to_float(pred) if pred else None, _to_float(gold)
    return {"pred": pred, "extractable": pred is not None,
            "correct": pv is not None and gv is not None and abs(pv - gv) < 1e-6}


def short_scores(text: str, row):
    """Exact answer after stripping whitespace/quotes/final period; format compliance = answer-type-only output."""
    clean = text.strip().strip("\"'`").rstrip(".").strip()
    pattern = {0: "(" + "|".join(MONTHS) + ")", 1: r"\d+", 2: "[A-Z]{2}"}[int(row["family"])]
    compliant = re.fullmatch(pattern, clean) is not None
    return {"pred": clean[:80], "format_compliant": compliant, "correct": clean == row["answer"],
            "contains_answer": re.search(rf"\b{re.escape(row['answer'])}\b", text) is not None}


def file_sha256(path: Path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest() if Path(path).exists() else None
