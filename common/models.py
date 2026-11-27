"""Pinned model/tokenizer loading. Revisions come from data/local_source_revisions.json (course lock)."""
from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common.runtime import device, revisions

REPOS = {"base": ("model_base", "Qwen/Qwen2.5-1.5B"),
         "target": ("model_target", "Qwen/Qwen2.5-1.5B-Instruct"),
         "draft": ("model_draft", "Qwen/Qwen2.5-0.5B-Instruct")}


def revision(name):
    key, repo = REPOS[name]
    lock = revisions()
    if lock is None:
        raise RuntimeError("data/local_source_revisions.json missing; run the course setup_data.py first")
    return repo, lock["revisions"][key]


def load_tokenizer(name):
    repo, rev = revision(name)
    return AutoTokenizer.from_pretrained(repo, revision=rev, use_fast=True)


def load_model(name, dtype=torch.float16, dev=None, attn="sdpa"):
    repo, rev = revision(name)
    model = AutoModelForCausalLM.from_pretrained(repo, revision=rev, torch_dtype=dtype, attn_implementation=attn)
    model.requires_grad_(False)  # evaluation/compression only; trainable adapters are added explicitly
    return model.to(dev or device()).eval()


def model_record(name):
    repo, rev = revision(name)
    return {"repo": repo, "revision": rev}


@torch.no_grad()
def clone_state(model):
    """CPU copy of every parameter/buffer so each compression condition can restart from unchanged weights."""
    return {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}


@torch.no_grad()
def restore_state(model, state):
    model.load_state_dict(state, strict=True)
