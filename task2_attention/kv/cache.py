"""Task 2C cache policies: build each compressed context cache from the full FP16 context cache.

All policies start from the same FP16 cache produced by prefilling the context tokens (positions 0..L-1, keys stored
after rotary embedding). Each builder returns a `Compressed` object holding
  * the FP16 *working* tensors handed to the model's ordinary SDPA attention (evicted policies: only the kept rows;
    quantized policies: the dequantized FP16 reconstruction of every row),
  * the actual serialized bytes of what would be stored (packed codes + metadata + FP16 rows + int32 indices).
Retained rows keep their original absolute rotary positions: keys are stored post-RoPE and never re-rotated, and the
question/generated tokens are appended with position_ids = absolute positions (L, L+1, ...) while cache_position =
physical cache indices (N, N+1, ...), so the physical length may be shorter than the absolute position.

Policies (budget = actual bytes of the INT4 channel-wise-K/token-wise-V cache of the same context, M_4(L)):
  fp16_full           unchanged FP16 reference.
  evict_sink_recent   FP16: 8 sinks + the most recent positions; one int32 index list shared by all layers.
  evict_qaware        FP16: 8 sinks + 64 most recent + top question-aware positions, selected per layer
                      (n_l int32 index lists). Same N in every layer.
  int4_tokenwise      INT4, K and V token-wise.
  int4_kivi           INT4, K channel-wise, V token-wise (the budget reference itself).
  hybrid_qaware_int2  FP16 for 8 sinks + 64 recent + top question-aware positions (per layer, int32 indices); every
                      other position INT2 (K channel-wise, V token-wise) in complete 64-token groups of the remaining
                      positions in order; the incomplete remainder of those positions stays FP16.
Each eviction/hybrid policy keeps the largest N whose total bytes (incl. indices, metadata, residual) <= budget.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch
from transformers import DynamicCache
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

from common.runtime import sync
from task2_attention.kv import packing

N_SINK, N_RECENT = 8, 64
IDX_BYTES = 4  # int32 absolute position per stored index
POLICIES = ("fp16_full", "evict_sink_recent", "evict_qaware", "int4_tokenwise", "int4_kivi", "hybrid_qaware_int2")
QUANT = {"int4_tokenwise": (4, "token", "token"), "int4_kivi": (4, "channel", "token")}
HYBRID_BITS = 2


def dims(model):
    c = model.config
    return {"n_layers": c.num_hidden_layers, "n_kv_heads": c.num_key_value_heads,
            "head_dim": getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads,
            "n_heads": c.num_attention_heads}


def fp16_token_bytes(d):
    """FP16 bytes of one cached position in one layer (K and V)."""
    return 2 * d["n_kv_heads"] * d["head_dim"] * 2


@dataclass
class Compressed:
    policy: str
    keys: list
    values: list
    L_phys: int
    L_abs: int
    context_bytes: int
    byte_parts: dict
    kept: list | None = None             # per-layer LongTensor of FP16-selected positions (eviction / hybrid)
    quant: dict | None = None            # decode-time group quantization state (C3 policies)
    info: dict = field(default_factory=dict)

    def new_cache(self):
        """Fresh DynamicCache with private copies (the decode passes must not modify the snapshot)."""
        return DynamicCache(ddp_cache_data=[(k.clone(), v.clone()) for k, v in zip(self.keys, self.values)])


def snapshot(cache):
    return [l.keys for l in cache.layers], [l.values for l in cache.layers]


def clone_cache(cache):
    return DynamicCache(ddp_cache_data=[(l.keys.clone(), l.values.clone()) for l in cache.layers])


# ----------------------------------------------------------------------------------------------- scoring


@torch.no_grad()
def question_scores(model, ctx_cache, q_ids, L_ctx):
    """Question-aware importance of each context position, per layer (SnapKV-inspired, simplified, fixed).

    Runs the question suffix once over a copy of the full FP16 context cache, capturing each layer's rotary-positioned
    query projections with a pre-hook (the model itself stays on SDPA). Then, per layer, FP32 attention of those
    queries against the cached keys (context + causal question keys), softmax per (head, query), and the probability
    mass on each context position summed over all query heads and all question positions -> one score per position
    per layer (shared by the heads of that layer).
    """
    cache = clone_cache(ctx_cache)
    captured, hooks = {}, []
    for i, layer in enumerate(model.model.layers):
        def pre(mod, args, kwargs, i=i):
            h = kwargs.get("hidden_states", args[0] if args else None)
            cos, sin = kwargs["position_embeddings"]
            q = mod.q_proj(h).view(*h.shape[:-1], -1, mod.head_dim).transpose(1, 2)
            captured[i] = apply_rotary_pos_emb(q, q, cos, sin)[0]
        hooks.append(layer.self_attn.register_forward_pre_hook(pre, with_kwargs=True))
    dev = next(model.parameters()).device
    n_q = len(q_ids)
    try:
        model(input_ids=torch.tensor([q_ids], device=dev), past_key_values=cache, use_cache=True,
              position_ids=torch.arange(L_ctx, L_ctx + n_q, device=dev)[None],
              cache_position=torch.arange(L_ctx, L_ctx + n_q, device=dev), logits_to_keep=1)
    finally:
        for h in hooks:
            h.remove()
    scores = []
    qpos = torch.arange(L_ctx, L_ctx + n_q, device=dev)[:, None]
    allowed = torch.arange(L_ctx + n_q, device=dev)[None, :] <= qpos                      # [n_q, L + n_q]
    for i, layer in enumerate(model.model.layers):
        q = captured[i].float()                                                           # [1, H, n_q, d]
        k = cache.layers[i].keys.float()                                                  # [1, H_kv, L+n_q, d]
        k = k.repeat_interleave(q.shape[1] // k.shape[1], dim=1)
        s = (q @ k.transpose(-1, -2)) * layer.self_attn.scaling
        p = torch.softmax(s.masked_fill(~allowed, float("-inf")), dim=-1)
        scores.append(p[..., :L_ctx].sum(dim=(0, 1, 2)))
    del cache, captured
    return scores


# ----------------------------------------------------------------------------------------------- selection


def sink_recent_positions(L, N, device):
    if N >= L:
        return torch.arange(L, device=device)
    return torch.cat([torch.arange(N_SINK, device=device), torch.arange(L - (N - N_SINK), L, device=device)])


def qaware_positions(score, L, N):
    """8 sinks + 64 most recent always; the remaining N - 72 slots go to the highest-scoring other positions."""
    dev = score.device
    if N >= L:
        return torch.arange(L, device=dev)
    forced = torch.cat([torch.arange(min(N_SINK, L), device=dev), torch.arange(max(0, L - N_RECENT), L, device=dev)])
    forced = torch.unique(forced)
    s = score.clone().float()
    s[forced] = float("-inf")
    extra = torch.topk(s, N - forced.numel()).indices if N > forced.numel() else forced[:0]
    return torch.sort(torch.cat([forced, extra])).values


def eviction_count(budget, d, L, shared_index):
    """Largest N with FP16 rows + int32 indices <= budget (index list once if shared, else once per layer)."""
    per_tok = d["n_layers"] * fp16_token_bytes(d) + IDX_BYTES * (1 if shared_index else d["n_layers"])
    return min(L, budget // per_tok)


def hybrid_bytes(N, L, d, bits=HYBRID_BITS):
    """Total bytes of the hybrid with N FP16-selected positions per layer (vectorised over N tensors)."""
    M = L - N
    G, r = M // packing.GROUP, M % packing.GROUP
    ch = 2 * d["n_kv_heads"] * d["head_dim"]
    per_layer = (N + r) * fp16_token_bytes(d) + G * ch * (packing.GROUP * bits // 8 + packing.META_BYTES) \
        + IDX_BYTES * N
    return d["n_layers"] * per_layer


def hybrid_count(budget, d, L):
    N = torch.arange(min(L, N_SINK + N_RECENT), L + 1)
    ok = hybrid_bytes(N, L, d) <= budget
    if not ok.any():
        raise ValueError("budget cannot hold the 72 mandatory FP16 positions")
    return int(N[ok].max())


# ----------------------------------------------------------------------------------------------- builders


def _timed(fn):
    sync()
    t = time.perf_counter()
    out = fn()
    sync()
    return out, (time.perf_counter() - t) * 1000


def build_fp16(K, V, L):
    nbytes = sum(2 * (k.numel() + v.numel()) for k, v in zip(K, V))
    return Compressed("fp16_full", K, V, L, L, nbytes, {"fp16_rows": nbytes})


def build_eviction(policy, K, V, L, budget, d, scores=None):
    dev = K[0].device
    shared = policy == "evict_sink_recent"
    N = eviction_count(budget, d, L, shared)

    def select():
        if shared:
            pos = sink_recent_positions(L, N, dev)
            return [pos] * len(K)
        return [qaware_positions(s, L, N) for s in scores]
    kept, select_ms = _timed(select)

    def gather():
        return [k.index_select(2, p) for k, p in zip(K, kept)], [v.index_select(2, p) for v, p in zip(V, kept)]
    (Ks, Vs), gather_ms = _timed(gather)
    index_lists = [kept[0].to(torch.int32)] if shared else [p.to(torch.int32) for p in kept]
    rows = sum(2 * (k.numel() + v.numel()) for k, v in zip(Ks, Vs))
    idx = sum(4 * t.numel() for t in index_lists)
    return Compressed(policy, Ks, Vs, N, L, rows + idx, {"fp16_rows": rows, "indices": idx}, kept=kept,
                      info={"N_fp16": N, "shared_index": shared, "select_ms": select_ms, "gather_ms": gather_ms})


def build_quant(policy, K, V, L, d):
    bits, k_layout, v_layout = QUANT[policy]
    packed, pack_ms = _timed(lambda: [(packing.pack(k, bits, k_layout), packing.pack(v, bits, v_layout))
                                      for k, v in zip(K, V)])
    (Kw, Vw), unpack_ms = _timed(lambda: ([packing.unpack(pk) for pk, _ in packed],
                                          [packing.unpack(pv) for _, pv in packed]))
    parts = {}
    for pk, pv in packed:
        for p in (pk, pv):
            for name, b in p.parts().items():
                parts[name] = parts.get(name, 0) + b
    total = sum(parts.values())
    G = (L // packing.GROUP) * packing.GROUP
    recon = {"k_rel_err": _mean([packing.rel_error(k[:, :, :G], kw[:, :, :G]) for k, kw in zip(K, Kw)]) if G else None,
             "v_rel_err": _mean([packing.rel_error(v[:, :, :G], vw[:, :, :G]) for v, vw in zip(V, Vw)]) if G else None,
             "k_rel_err_max_layer": max(packing.rel_error(k[:, :, :G], kw[:, :, :G]) for k, kw in zip(K, Kw)) if G else None,
             "v_rel_err_max_layer": max(packing.rel_error(v[:, :, :G], vw[:, :, :G]) for v, vw in zip(V, Vw)) if G else None}
    return Compressed(policy, Kw, Vw, L, L, total, parts,
                      quant={"bits": bits, "k_layout": k_layout, "v_layout": v_layout, "q_upto": G,
                             "decode_groups_quantized": 0},
                      info={"pack_ms": pack_ms, "unpack_ms": unpack_ms, "recon": recon})


def build_hybrid(K, V, L, budget, d, scores):
    N = hybrid_count(budget, d, L)
    kept, select_ms = _timed(lambda: [qaware_positions(s, L, N) for s in scores])
    Kw, Vw, parts, rk, rv = [], [], {}, [], []
    pack_ms = unpack_ms = 0.0
    for k, v, sel in zip(K, V, kept):
        low_mask = torch.ones(L, dtype=torch.bool, device=k.device)
        low_mask[sel] = False
        low = low_mask.nonzero().squeeze(-1)                       # remaining positions, in order
        G = (low.numel() // packing.GROUP) * packing.GROUP
        lowq, lowr = low[:G], low[G:]
        (pk, pv), t1 = _timed(lambda: (packing.pack(k.index_select(2, lowq), HYBRID_BITS, "channel"),
                                       packing.pack(v.index_select(2, lowq), HYBRID_BITS, "token")))
        (kq, vq), t2 = _timed(lambda: (packing.unpack(pk), packing.unpack(pv)))
        pack_ms, unpack_ms = pack_ms + t1, unpack_ms + t2
        kw, vw = k.clone(), v.clone()                              # FP16 rows (selected + residual) stay exact
        kw[:, :, lowq], vw[:, :, lowq] = kq, vq
        Kw.append(kw)
        Vw.append(vw)
        if G:
            rk.append(packing.rel_error(k[:, :, lowq], kq))
            rv.append(packing.rel_error(v[:, :, lowq], vq))
        for p in (pk, pv):
            for name, b in p.parts().items():
                parts[name] = parts.get(name, 0) + b
        fp16 = 2 * (sel.numel() + lowr.numel()) * 2 * k.shape[1] * k.shape[3]
        parts["fp16_rows"] = parts.get("fp16_rows", 0) + fp16
        parts["indices"] = parts.get("indices", 0) + IDX_BYTES * sel.numel()
    total = sum(parts.values())
    assert total == int(hybrid_bytes(torch.tensor(N), L, d)), (total, hybrid_bytes(torch.tensor(N), L, d))
    return Compressed("hybrid_qaware_int2", Kw, Vw, L, L, total, parts, kept=kept,
                      info={"N_fp16": N, "low_bit_groups_per_layer": (L - N) // packing.GROUP,
                            "fp16_residual_per_layer": (L - N) % packing.GROUP, "select_ms": select_ms,
                            "pack_ms": pack_ms, "unpack_ms": unpack_ms,
                            "recon": {"k_rel_err": _mean(rk), "v_rel_err": _mean(rv)}})


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def quantize_completed_groups(cache, q):
    """Decode-time rule for C3: once appended FP16 rows complete a 64-token group, pack/unpack that group in place."""
    if q is None:
        return
    L_now = cache.layers[0].keys.shape[2]
    while L_now - q["q_upto"] >= packing.GROUP:
        a, b = q["q_upto"], q["q_upto"] + packing.GROUP
        for layer in cache.layers:
            layer.keys[:, :, a:b] = packing.fake_quant(layer.keys[:, :, a:b], q["bits"], q["k_layout"])
            layer.values[:, :, a:b] = packing.fake_quant(layer.values[:, :, a:b], q["bits"], q["v_layout"])
        q["q_upto"] = b
        q["decode_groups_quantized"] += 1


def live_bytes(cache, comp, d, q=None):
    """Serialized bytes of the whole live cache at the end of decoding (context component + decode component).
    `q` is the per-pass copy of comp.quant updated by quantize_completed_groups."""
    L_now = cache.layers[0].keys.shape[2]
    if comp.quant is not None:
        q_upto = q["q_upto"]
        per_group = 2 * d["n_kv_heads"] * d["head_dim"] * (packing.GROUP * q["bits"] // 8 + packing.META_BYTES)
        return d["n_layers"] * ((q_upto // packing.GROUP) * per_group + (L_now - q_upto) * fp16_token_bytes(d))
    return comp.context_bytes + (L_now - comp.L_phys) * d["n_layers"] * fp16_token_bytes(d)
