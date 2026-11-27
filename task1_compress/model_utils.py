"""Eligible projections, parameter accounting and a sequential (block-by-block) calibration engine.

Block l's calibration inputs come from blocks 0..l-1 *after* they were compressed, as in the Wanda/AWQ/GPTQ
reference implementations. Inside a block, all sub-layer statistics come from one forward of the block before it
is modified. Statistics per input group: G = sum_t x_t x_t^T (FP32), sum_t |x_t|, token count.
"""
from __future__ import annotations

import torch

PROJ = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
GROUPS = {"attn_in": ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
          "o_in": ("self_attn.o_proj",),
          "mlp_in": ("mlp.gate_proj", "mlp.up_proj"),
          "down_in": ("mlp.down_proj",)}
LINEAR_GROUP = {name: g for g, names in GROUPS.items() for name in names}


def blocks(model):
    return model.model.layers


def sub(module, dotted):
    for part in dotted.split("."):
        module = getattr(module, part)
    return module


def eligible(model):
    """[(block index, 'self_attn.q_proj', nn.Linear)] for every eligible projection."""
    out = []
    for i, block in enumerate(blocks(model)):
        for names in GROUPS.values():
            for name in names:
                out.append((i, name, sub(block, name)))
    return out


def parameter_accounting(model):
    """Counts each tensor once (tied input/output embeddings share storage)."""
    seen, total = set(), 0
    for p in model.parameters():
        if p.data_ptr() in seen:
            continue
        seen.add(p.data_ptr())
        total += p.numel()
    elig = sum(lin.weight.numel() for _, _, lin in eligible(model))
    tied = model.get_input_embeddings().weight.data_ptr() == model.get_output_embeddings().weight.data_ptr()
    return {"unique_parameters": total, "eligible_weights": elig, "other_parameters": total - elig,
            "tied_embeddings": bool(tied), "fp16_total_bytes": 2 * total, "fp16_other_bytes": 2 * (total - elig),
            "fp16_eligible_bytes": 2 * elig}


@torch.no_grad()
def capture_inputs(model, seqs, batch_size=8):
    """Hidden states entering block 0 and the keyword arguments the block receives."""
    dev = next(model.parameters()).device
    inputs, kwargs_store = [], {}

    class Stop(Exception):
        pass

    def hook(_module, args, kwargs):
        inputs.append((args[0] if args else kwargs["hidden_states"]).detach())
        kwargs_store.update({k: v for k, v in kwargs.items() if k != "hidden_states"})
        raise Stop

    handle = blocks(model)[0].register_forward_pre_hook(hook, with_kwargs=True)
    try:
        for start in range(0, len(seqs), batch_size):
            try:
                model(seqs[start:start + batch_size].to(dev), use_cache=False)
            except Stop:
                pass
    finally:
        handle.remove()
    assert all(x.shape == inputs[0].shape for x in inputs), "Use a batch size that divides the calibration set"
    kwargs_store["use_cache"] = False
    kwargs_store.pop("past_key_values", None)
    kwargs_store.pop("past_key_value", None)
    return inputs, kwargs_store


def run_block(block, x, kwargs):
    out = block(x, **kwargs)
    return out[0] if isinstance(out, tuple) else out


class GroupStats:
    def __init__(self, dim, dev, gram=True):
        self.gram = torch.zeros(dim, dim, dtype=torch.float32, device=dev) if gram else None
        self.sq = torch.zeros(dim, dtype=torch.float32, device=dev)
        self.abs = torch.zeros(dim, dtype=torch.float32, device=dev)
        self.count = 0

    def add(self, x):
        x = x.reshape(-1, x.shape[-1]).float()
        if self.gram is not None:
            self.gram.addmm_(x.T, x)
        self.sq += (x * x).sum(0)
        self.abs += x.abs().sum(0)
        self.count += x.shape[0]

    @property
    def col_norm(self):  # ||X_j||_2 over all calibration tokens
        return self.sq.sqrt()

    @property
    def abs_mean(self):
        return self.abs / self.count


@torch.no_grad()
def collect_block_stats(block, inputs, kwargs, gram=True):
    dev = inputs[0].device
    stats, handles = {}, []
    for group, names in GROUPS.items():
        lin = sub(block, names[0])
        stats[group] = GroupStats(lin.in_features, dev, gram)
        handles.append(lin.register_forward_hook(lambda m, a, o, g=group: stats[g].add(a[0])))
    try:
        for x in inputs:
            run_block(block, x, kwargs)
    finally:
        for h in handles:
            h.remove()
    return stats


def output_error(w_orig, w_eff, gram):
    """Relative layer-output error on the calibration inputs: ||(W'-W)X||^2 / ||WX||^2 via the Gram matrix."""
    w_orig, w_eff = w_orig.float(), w_eff.float()
    delta = w_eff - w_orig
    num = ((delta @ gram) * delta).sum()
    den = ((w_orig @ gram) * w_orig).sum()
    return float(num / den)


@torch.no_grad()
def sequential(model, seqs, compress_block, batch_size=8, gram=True, log=print):
    """Run compress_block(index, block, stats) block by block; returns its per-block records."""
    inputs, kwargs = capture_inputs(model, seqs, batch_size)
    records = []
    for i, block in enumerate(blocks(model)):
        stats = collect_block_stats(block, inputs, kwargs, gram)
        records.append(compress_block(i, block, stats))
        del stats
        inputs = [run_block(block, x, kwargs) for x in inputs]
        if log and (i % 7 == 6 or i == len(blocks(model)) - 1):
            log(f"  block {i + 1}/{len(blocks(model))} done")
    return records
