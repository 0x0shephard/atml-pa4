"""Task 2B model: a 2-block pre-norm decoder-only Transformer whose ONLY varying part is the attention operator.

Fixed: vocab 256, d_model 128, 4 heads x 32, 4x GELU MLP, learned token embeddings + fixed sinusoidal positions,
LayerNorm pre-norm, final LayerNorm, untied 256-way output head (logits read at query positions only).

Attention variants (arch names used everywhere in Part B):
  dense      causal softmax attention, j <= i (SDPA, is_causal=True).
  window     causal sliding window W=64: j in [i-63, i].
  localdil   per block, heads 0-1 attend the preceding 64 positions (j in [i-63, i]); heads 2-3 attend the 64
             dilated offsets {0, 4, ..., 252} back (j = i - 4m, m = 0..63, j >= 0). Causal.
  linear     causal ELU+1 linear attention:  S_t = S_{t-1} + phi(k_t) v_t^T,  z_t = z_{t-1} + phi(k_t),
             out_t = phi(q_t)^T S_t / (phi(q_t)^T z_t + eps),  phi(x) = ELU(x) + 1, eps = 1e-6.
  gated      (B3) the same linear attention with a per-head write gate beta_t = sigmoid(w_h . x_t + b_h) computed from
             the block input x_t:  S_t = S_{t-1} + beta_t phi(k_t) v_t^T,  z_t = z_{t-1} + beta_t phi(k_t).
             State per head is identical to `linear` (32x32 + 32 floats); extra parameters per layer = 4 x (128 + 1).

Implementations (`impl`) compute exactly the same function; they differ only in what they materialise:
  softmax variants: "mask"    -> SDPA with an explicit dense [H, L, L] boolean mask (correctness implementation;
                                 dense compute, NOT an efficient sparse kernel);
                    "blocked" -> local windows computed block-by-block (O(L * 2W) scores, no L x L mask); the dilated
                                 heads become a W=64 sliding window over each residue class i mod 4.
  linear variants:  "chunked" -> chunks of 64: intra-chunk masked quadratic form + inter-chunk FP32 prefix states
                                 (materialises L/64 states of 32x32 per head);
                    "cumsum"  -> parallel cumulative sum (materialises one 32x32 state per position: L x 32 x 32);
                    "quadratic" -> masked (phi(Q) phi(K)^T) V, materialises L x L;
                    "recurrent" -> explicit Python loop over t (reference for tests only).
"""
from __future__ import annotations


import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB, D_MODEL, N_HEADS, N_LAYERS, MLP_MULT = 256, 128, 4, 2, 4
WINDOW, DILATION, DILATED_POSITIONS = 64, 4, 64
ARCHS = ("dense", "window", "localdil", "linear", "gated")
EPS = 1e-6


def sinusoidal(T, d, device=None):
    pos = torch.arange(T, dtype=torch.float32, device=device)[:, None]
    i = torch.arange(0, d, 2, dtype=torch.float32, device=device)
    angle = pos / (10000 ** (i / d))
    pe = torch.zeros(T, d, device=device)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(angle), torch.cos(angle)
    return pe


# ------------------------------------------------------------------------------------------- masks / theory


def head_masks(arch, T, device=None):
    """Boolean [H, T, T] allowed-pair masks (True = attend) for the softmax variants."""
    i = torch.arange(T, device=device)[:, None]
    j = torch.arange(T, device=device)[None, :]
    back = i - j
    causal = back >= 0
    local = causal & (back < WINDOW)
    dilated = causal & (back % DILATION == 0) & (back <= DILATION * (DILATED_POSITIONS - 1))
    if arch == "dense":
        return causal.expand(N_HEADS, T, T)
    if arch == "window":
        return local.expand(N_HEADS, T, T)
    if arch == "localdil":
        return torch.stack([local, local, dilated, dilated])
    raise ValueError(f"{arch} has no softmax mask")


# ------------------------------------------------------------------------------------------- operators


def sliding_window_blocked(q, k, v, W):
    """Causal sliding-window attention j in [i-W+1, i] without an L x L matrix.

    Pads L to a multiple of W, splits into blocks of W queries; block b attends to keys in blocks b-1 and b
    (2W keys), with the exact window/causal mask applied inside that [W, 2W] tile.
    """
    Bsz, H, L, d = q.shape
    pad = (-L) % W
    if pad:
        q, k, v = (F.pad(t, (0, 0, 0, pad)) for t in (q, k, v))
    n = (L + pad) // W
    qb = q.reshape(Bsz, H, n, W, d)
    kb, vb = k.reshape(Bsz, H, n, W, d), v.reshape(Bsz, H, n, W, d)
    prev = lambda t: torch.cat([torch.zeros_like(t[:, :, :1]), t[:, :, :-1]], dim=2)
    k2, v2 = torch.cat([prev(kb), kb], dim=3), torch.cat([prev(vb), vb], dim=3)        # [B, H, n, 2W, d]
    a = torch.arange(W, device=q.device)[:, None] + W                                  # query index inside 2W
    c = torch.arange(2 * W, device=q.device)[None, :]
    allowed = (c <= a) & (a - c < W)                                                    # [W, 2W]
    first = allowed & (c >= W)                                                          # block 0 has no previous
    mask = torch.stack([first] + [allowed] * (n - 1)) if n > 1 else first[None]
    flat = lambda t: t.reshape(Bsz, H * n, t.shape[3], d)                             # 4-D for fused SDPA
    out = F.scaled_dot_product_attention(flat(qb), flat(k2), flat(v2), attn_mask=mask.repeat(H, 1, 1))
    return out.reshape(Bsz, H, n * W, d)[:, :, :L]


def dilated_blocked(q, k, v, W, r):
    """Attend offsets {0, r, ..., r(W-1)} back: a width-W sliding window inside each residue class i mod r."""
    Bsz, H, L, d = q.shape
    pad = (-L) % r
    if pad:
        q, k, v = (F.pad(t, (0, 0, 0, pad)) for t in (q, k, v))
    m = (L + pad) // r
    split = lambda t: t.reshape(Bsz, H, m, r, d).transpose(2, 3).reshape(Bsz, H * r, m, d)
    out = sliding_window_blocked(split(q), split(k), split(v), W)
    out = out.reshape(Bsz, H, r, m, d).transpose(2, 3).reshape(Bsz, H, m * r, d)
    return out[:, :, :L]


def phi(x):
    return F.elu(x) + 1.0


def linear_attention(fq, fk, v, impl="chunked", chunk=64):
    """Causal linear attention given feature maps fq = phi(q), fk = (gate *) phi(k); all [B, H, L, dh]. FP32."""
    fq, fk, v = fq.float(), fk.float(), v.float()
    if impl == "recurrent":
        Bsz, H, L, dh = fq.shape
        S = fq.new_zeros(Bsz, H, dh, v.shape[-1])
        z = fq.new_zeros(Bsz, H, dh)
        outs = []
        for t in range(L):
            S = S + fk[:, :, t, :, None] * v[:, :, t, None, :]
            z = z + fk[:, :, t]
            num = torch.einsum("bhd,bhde->bhe", fq[:, :, t], S)
            outs.append(num / ((fq[:, :, t] * z).sum(-1, keepdim=True) + EPS))
        return torch.stack(outs, dim=2)
    if impl == "cumsum":
        S = torch.cumsum(fk[..., :, None] * v[..., None, :], dim=2)                  # [B, H, L, dh, dv]
        z = torch.cumsum(fk, dim=2)
        num = torch.einsum("bhld,bhlde->bhle", fq, S)
        return num / ((fq * z).sum(-1, keepdim=True) + EPS)
    if impl == "quadratic":
        L = fq.shape[2]
        a = (fq @ fk.transpose(-1, -2)) * torch.ones(L, L, device=fq.device).tril()
        return (a @ v) / (a.sum(-1, keepdim=True) + EPS)
    if impl == "chunked":
        Bsz, H, L, dh = fq.shape
        pad = (-L) % chunk
        if pad:
            fq, fk, v = (F.pad(t, (0, 0, 0, pad)) for t in (fq, fk, v))
        n = (L + pad) // chunk
        qc, kc, vc = (t.reshape(Bsz, H, n, chunk, t.shape[-1]) for t in (fq, fk, v))
        # state entering chunk c = sum over all previous chunks (exclusive prefix sum of per-chunk states)
        chunk_S = torch.einsum("bhncd,bhnce->bhnde", kc, vc)
        chunk_z = kc.sum(3)
        S_prev = torch.cumsum(chunk_S, dim=2) - chunk_S
        z_prev = torch.cumsum(chunk_z, dim=2) - chunk_z
        tri = torch.ones(chunk, chunk, device=fq.device).tril()
        a = (qc @ kc.transpose(-1, -2)) * tri                                         # intra-chunk, causal
        num = a @ vc + torch.einsum("bhncd,bhnde->bhnce", qc, S_prev)
        den = a.sum(-1) + torch.einsum("bhncd,bhnd->bhnc", qc, z_prev)
        out = num / (den[..., None] + EPS)
        return out.reshape(Bsz, H, n * chunk, -1)[:, :, :L]
    raise ValueError(impl)


class Attention(nn.Module):
    def __init__(self, arch, impl=None):
        super().__init__()
        self.arch, self.impl = arch, impl
        self.qkv = nn.Linear(D_MODEL, 3 * D_MODEL)
        self.out = nn.Linear(D_MODEL, D_MODEL)
        self.gate = nn.Linear(D_MODEL, N_HEADS) if arch == "gated" else None   # B3 write gate (w_h, b_h)
        self._mask_cache = {}

    def default_impl(self):
        return self.impl or ("chunked" if self.arch in ("linear", "gated") else "mask")

    def mask(self, arch, T, device):
        key = (arch, T, str(device))
        if key not in self._mask_cache:
            self._mask_cache = {key: head_masks(arch, T, device)}
        return self._mask_cache[key]

    def forward(self, x, arch=None, impl=None):
        """`arch` / `impl` overrides are used for test-time-only masking of a trained dense model."""
        arch = arch or self.arch
        impl = impl or self.default_impl()
        Bsz, L, _ = x.shape
        q, k, v = self.qkv(x).view(Bsz, L, 3, N_HEADS, D_MODEL // N_HEADS).permute(2, 0, 3, 1, 4)
        if arch == "dense":
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        elif arch in ("window", "localdil") and impl == "mask":
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=self.mask(arch, L, x.device))
        elif arch == "window" and impl == "blocked":
            o = sliding_window_blocked(q, k, v, WINDOW)
        elif arch == "localdil" and impl == "blocked":
            o = torch.cat([sliding_window_blocked(q[:, :2], k[:, :2], v[:, :2], WINDOW),
                           dilated_blocked(q[:, 2:], k[:, 2:], v[:, 2:], DILATED_POSITIONS, DILATION)], dim=1)
        elif arch in ("linear", "gated"):
            fk = phi(k.float())
            if arch == "gated":
                beta = torch.sigmoid(self.gate(x).float()).transpose(1, 2)            # [B, H, L]
                fk = fk * beta[..., None]
            o = linear_attention(phi(q.float()), fk, v, impl=impl).to(x.dtype)
        else:
            raise ValueError((arch, impl))
        return self.out(o.transpose(1, 2).reshape(Bsz, L, D_MODEL))


class Block(nn.Module):
    def __init__(self, arch, impl=None):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(D_MODEL), nn.LayerNorm(D_MODEL)
        self.attn = Attention(arch, impl)
        self.mlp = nn.Sequential(nn.Linear(D_MODEL, MLP_MULT * D_MODEL), nn.GELU(),
                                 nn.Linear(MLP_MULT * D_MODEL, D_MODEL))

    def forward(self, x, arch=None, impl=None):
        x = x + self.attn(self.ln1(x), arch, impl)
        return x + self.mlp(self.ln2(x))


class MQARModel(nn.Module):
    def __init__(self, arch, impl=None):
        super().__init__()
        assert arch in ARCHS, arch
        self.arch = arch
        self.embed = nn.Embedding(VOCAB, D_MODEL)
        self.blocks = nn.ModuleList([Block(arch, impl) for _ in range(N_LAYERS)])
        self.ln_f = nn.LayerNorm(D_MODEL)
        self.head = nn.Linear(D_MODEL, VOCAB)
        self._pe = None

    def positions(self, T, device):
        if self._pe is None or self._pe.shape[0] < T or self._pe.device != device:
            self._pe = sinusoidal(max(T, 256), D_MODEL, device)
        return self._pe[:T]

    def forward(self, tokens=None, embeddings=None, arch=None, impl=None):
        """tokens [B, T] -> logits [B, T, 256]. `embeddings` [B, T, d] replaces the token lookup (inference sweep)."""
        x = self.embed(tokens) if embeddings is None else embeddings
        x = x + self.positions(x.shape[1], x.device).to(x.dtype)
        for block in self.blocks:
            x = block(x, arch, impl)
        return self.head(self.ln_f(x))


def count_params(model):
    return sum(p.numel() for p in model.parameters())


# ------------------------------------------------------------------------------------------- theory (T = 256)


def reach_matrix(arch, T=256):
    """[T, T] bool: can information at position j reach query i through the 2 attention layers (any heads)?
    Offset 0 is in every pattern, so one-layer paths are included. Linear variants reach everything."""
    if arch in ("linear", "gated"):
        return torch.ones(T, T).tril().bool()
    union = head_masks(arch, T).any(0).float()
    return (union @ union) > 0


def theory(T=256, bytes_per=4):
    """Attended (query, key) pairs, per-sequence persistent decode state, and 2-layer reachability at length T.

    Decode state = what must be kept to emit the next token: K/V of retained positions for softmax variants
    (dense: all T; window: last 64; localdil: local heads last 64, dilated heads last 253 positions because
    different queries use different residues), the (S, z) state for linear variants. FP32 element size by default.
    """
    dh = D_MODEL // N_HEADS
    out = {}
    for arch in ARCHS:
        row = {}
        if arch in ("linear", "gated"):
            state_per_head = dh * dh + dh
            row["attended_pairs_per_layer"] = None
            row["state_floats_per_layer"] = N_HEADS * state_per_head
            row["state_bytes_per_layer"] = N_HEADS * state_per_head * bytes_per
            row["note"] = "fixed-size recurrent state; every past token is summarised, none is retrievable exactly"
            row["reachable_fraction_of_past"] = 1.0
        else:
            m = head_masks(arch, T)
            pairs = m.sum(dim=(1, 2))
            row["attended_pairs_per_head"] = pairs.tolist()
            row["attended_pairs_per_layer"] = int(pairs.sum())
            row["max_keys_per_query_per_head"] = m.sum(-1).amax(-1).tolist()
            cached = {"dense": [T] * N_HEADS, "window": [WINDOW] * N_HEADS,
                      "localdil": [WINDOW, WINDOW, DILATION * (DILATED_POSITIONS - 1) + 1,
                                   DILATION * (DILATED_POSITIONS - 1) + 1]}[arch]
            cached = [min(c, T) for c in cached]
            row["cached_positions_per_head"] = cached
            row["state_bytes_per_layer"] = sum(2 * c * dh * bytes_per for c in cached)
            reach = reach_matrix(arch, T)
            row["two_layer_reachable_positions_mean"] = reach.sum(-1).float().mean().item()
            row["two_layer_max_reachable_distance"] = int(max((i - reach[i].nonzero().min()).item() for i in range(T)))
        row["state_bytes_total"] = row["state_bytes_per_layer"] * N_LAYERS
        out[arch] = row
    out["_meta"] = {"T": T, "bytes_per_element": bytes_per, "layers": N_LAYERS, "heads": N_HEADS, "head_dim": dh,
                    "dense_pairs_formula": "T(T+1)/2 per head", "params": {a: count_params(MQARModel(a)) for a in ARCHS}}
    return out
