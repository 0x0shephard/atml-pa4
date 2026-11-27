"""Task 2C prompt handling: chat template, context/question split, evaluation-only evidence tokens, answer extraction.

Every frozen case's user_text is "<ledger context ...>\\nQUESTION_BEGIN\\nWhat is the access code for <CASE>? Reply
with only five digits." We apply the tokenizer's chat template (default system prompt, add_generation_prompt=True)
to the unchanged user_text, tokenize the whole templated string once, and split the token sequence at the first
token that starts at or after the "QUESTION_BEGIN" marker:
  context  = tokens before the marker (system prompt + ledger)        -> prefilled, then compressed by each policy
  question = marker token onwards (question text + chat-template tail) -> identical token ids for every policy,
             processed after compression with FP16 cache entries.
The gold evidence character span is mapped to token indices through the tokenizer offset mapping; it is only used
to score retention, never passed to a selection policy.
"""
from __future__ import annotations

import re

MARKER = "QUESTION_BEGIN"
CODE_RE = re.compile(r"(?<!\d)(\d{5})(?!\d)")


def extract_code(text):
    """Deterministic extractor: the first run of exactly five digits (not part of a longer digit run), else None."""
    m = CODE_RE.search(text)
    return m.group(1) if m else None


def build(case, tok):
    text = tok.apply_chat_template([{"role": "user", "content": case["user_text"]}], tokenize=False,
                                   add_generation_prompt=True)
    assert text.count(case["user_text"]) == 1 and case["user_text"].count(MARKER) == 1
    user_off = text.index(case["user_text"])
    marker = text.index(MARKER)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = enc["input_ids"], enc["offset_mapping"]
    split = next(i for i, (s, e) in enumerate(offsets) if s >= marker)
    if split > 0 and offsets[split - 1][1] > marker:        # a token straddling the marker joins the question part
        split -= 1
    ev_s, ev_e = user_off + case["evidence_char_start"], user_off + case["evidence_char_end"]
    evidence = [i for i, (s, e) in enumerate(offsets) if s < ev_e and e > ev_s]
    assert evidence and max(evidence) < split, "evidence must lie inside the compressed context"
    answer_ids = tok(case["code"], add_special_tokens=False)["input_ids"]
    return {"id": case["id"], "text": text, "ids": ids, "ctx_ids": ids[:split], "q_ids": ids[split:],
            "L_ctx": split, "L_q": len(ids) - split, "L_total": len(ids), "evidence_tokens": evidence,
            "answer_ids": answer_ids, "code": case["code"], "target_tokens": case["target_tokens"],
            "position": case["position"], "distractors": case["distractors"],
            "question_text": text[offsets[split][0]:]}
