"""Task 2 unit tests (CPU, tiny shapes): python -m unittest tests.test_task2 -v"""
from __future__ import annotations

import math
import unittest

import torch
import torch.nn.functional as F

from task2_attention import mqar_model as mm
from task2_attention import ops
from task2_attention.kv import cache as C
from task2_attention.kv import packing
from task2_attention.kv.prompts import extract_code


def rand(*shape, seed=0, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=g).to(dtype)


class TestOps(unittest.TestCase):
    def setUp(self):
        self.q, self.k, self.v, self.do = (rand(2, 3, 97, 16, seed=s) for s in range(4))

    def grads(self, fn, **kw):
        q, k, v = (t.clone().requires_grad_(True) for t in (self.q, self.k, self.v))
        out = fn(q, k, v, **kw)
        return (out, *torch.autograd.grad(out, (q, k, v), self.do))

    def test_dense_matches_sdpa(self):
        ref = F.scaled_dot_product_attention(self.q, self.k, self.v, is_causal=True)
        self.assertLess((ops.dense_attention(self.q, self.k, self.v) - ref).abs().max().item(), 1e-5)

    def test_tiled_exact_forward_backward(self):
        ref = self.grads(ops.dense_attention)
        for bq, bk in ((32, 32), (17, 40), (128, 128)):
            for backward in ("recompute", "autograd"):
                got = self.grads(ops.tiled_attention, block_q=bq, block_k=bk, backward=backward)
                for a, b in zip(got, ref):
                    self.assertLess((a - b).abs().max().item(), 1e-5, (bq, bk, backward))

    def test_chunked_reference(self):
        out, dq, dk, dv = ops.reference_attention(self.q, self.k, self.v, grad_out=self.do, chunk=20)
        ref = self.grads(ops.dense_attention)
        for a, b in zip((out, dq, dk, dv), ref):
            self.assertLess((a - b).abs().max().item(), 1e-5)

    def test_causality(self):
        k2, v2 = self.k.clone(), self.v.clone()
        k2[..., 50:, :] += 3.0
        v2[..., 50:, :] -= 3.0
        for fn in (ops.dense_attention, ops.tiled_attention, ops.sdpa_attention):
            a, b = fn(self.q, self.k, self.v), fn(self.q, k2, v2)
            self.assertEqual((a[..., :50, :] - b[..., :50, :]).abs().max().item(), 0.0)

    def test_all_masked_rows_are_zero(self):
        mask = torch.ones(97, 97, dtype=torch.bool)
        mask[5:9] = False
        for fn in (ops.dense_attention, ops.tiled_attention):
            out, dq, dk, dv = self.grads(fn, mask=mask)
            self.assertTrue(torch.all(out[..., 5:9, :] == 0))
            self.assertTrue(torch.all(dq[..., 5:9, :] == 0))
            self.assertTrue(all(torch.isfinite(t).all() for t in (out, dq, dk, dv)))

    def test_extreme_scores_stable(self):
        q, k = self.q * 40, self.k * 40
        for fn in (ops.dense_attention, ops.tiled_attention):
            self.assertTrue(torch.isfinite(fn(q, k, self.v)).all())


class TestMQARModel(unittest.TestCase):
    def test_blocked_equals_mask(self):
        q, k, v = (rand(2, 4, 200, 32, seed=s) for s in range(3))
        for arch in ("window", "localdil"):
            m = mm.head_masks(arch, 200)
            ref = F.scaled_dot_product_attention(q, k, v, attn_mask=m)
            if arch == "window":
                got = mm.sliding_window_blocked(q, k, v, 64)
            else:
                got = torch.cat([mm.sliding_window_blocked(q[:, :2], k[:, :2], v[:, :2], 64),
                                 mm.dilated_blocked(q[:, 2:], k[:, 2:], v[:, 2:], 64, 4)], dim=1)
            self.assertLess((got - ref).abs().max().item(), 1e-5, arch)

    def test_dilated_offsets(self):
        m = mm.head_masks("localdil", 256)
        offsets = sorted((255 - torch.nonzero(m[2, 255]).squeeze(-1)).tolist())
        self.assertEqual(offsets, list(range(0, 253, 4)))
        self.assertEqual(int(m[0, 255].sum()), 64)

    def test_linear_impls_match_recurrence(self):
        q, k, v = (rand(2, 4, 150, 32, seed=s) for s in range(3))
        fq, fk = mm.phi(q), mm.phi(k) * torch.sigmoid(rand(2, 4, 150, 1, seed=9))
        ref = mm.linear_attention(fq, fk, v, "recurrent")
        for impl in ("cumsum", "quadratic", "chunked"):
            self.assertLess((mm.linear_attention(fq, fk, v, impl) - ref).abs().max().item(), 1e-4, impl)

    def test_model_causal_and_theory(self):
        torch.manual_seed(0)
        for arch in mm.ARCHS:
            model = mm.MQARModel(arch).eval()
            x = torch.randint(0, 256, (2, 256))
            x2 = x.clone()
            x2[:, 200:] = 7
            with torch.no_grad():
                a, b = model(x), model(x2)
            self.assertLess((a[:, :200] - b[:, :200]).abs().max().item(), 1e-4, arch)
        th = mm.theory()
        self.assertEqual(th["dense"]["attended_pairs_per_layer"], 4 * 256 * 257 // 2)
        self.assertEqual(th["window"]["two_layer_max_reachable_distance"], 126)
        self.assertEqual(th["gated"]["state_bytes_per_layer"], th["linear"]["state_bytes_per_layer"])
        extra = th["_meta"]["params"]["gated"] - th["_meta"]["params"]["linear"]
        self.assertEqual(extra, mm.N_LAYERS * mm.N_HEADS * (mm.D_MODEL + 1))
        self.assertLess(extra / th["_meta"]["params"]["linear"], 0.05)


class TestTrainProtocol(unittest.TestCase):
    def test_schedule_and_groups(self):
        from task2_attention import train_mqar as tm
        self.assertAlmostEqual(tm.lr_at(200), 8e-4)
        self.assertAlmostEqual(tm.lr_at(4500), 0.15 * 8e-4)
        self.assertAlmostEqual(tm.lr_at(1), 8e-4 / 200)
        self.assertEqual(len(set(tm.GROUPS["all"])), 42)
        self.assertEqual(set(tm.GROUPS["all"]), set(tm.GROUPS["B1"]) | set(tm.GROUPS["B2"]) | set(tm.GROUPS["B3"]))

    def test_batch_labels_at_query_positions(self):
        from task2_attention import train_mqar as tm
        from task2_attention.mqar_generator import make_example
        exs = [make_example("train", 4, "mixed", i) for i in range(3)]
        arr = tm._encode(exs)
        tokens, labels = tm.to_batch(arr, [0, 1, 2], torch.device("cpu"))
        for i, e in enumerate(exs):
            self.assertEqual(torch.nonzero(labels[i] >= 0).squeeze(-1).tolist(), e["query_positions"])
            self.assertEqual(labels[i, e["query_positions"]].tolist(), e["answer_ids"])
            self.assertEqual(tokens[i].tolist(), e["tokens"])


class TestPacking(unittest.TestCase):
    def test_roundtrip_and_bytes(self):
        for bits in (2, 4):
            codes = torch.randint(0, 2 ** bits, (3, 5, 64), dtype=torch.uint8)
            self.assertTrue(torch.equal(packing.unpack_codes(packing.pack_codes(codes, bits), bits), codes))
        x = rand(1, 2, 200, 128, dtype=torch.float16)
        for layout in ("token", "channel"):
            for bits in (2, 4):
                p = packing.pack(x, bits, layout)
                self.assertEqual(p.nbytes(), packing.kv_budget_bytes(200, 1, 2, 128, bits) // 2)  # one tensor of K/V
                y = packing.unpack(p)
                self.assertEqual(y.shape, x.shape)
                self.assertTrue(torch.equal(y[:, :, 192:], x[:, :, 192:]))            # FP16 trailing rows exact
                span = x.float().amax() - x.float().amin()
                self.assertLess((y[:, :, :192].float() - x[:, :, :192].float()).abs().max().item(),
                                span.item() / (2 ** bits - 1))

    def test_layouts_group_axes(self):
        x = torch.zeros(1, 1, 64, 128, dtype=torch.float16)
        x[0, 0, :, 0] = torch.arange(64, dtype=torch.float16)      # channel 0 varies along tokens only
        ch = packing.fake_quant(x, 4, "channel")
        self.assertTrue(torch.equal(ch[0, 0, :, 1:], x[0, 0, :, 1:]))  # other channels: constant groups, exact
        self.assertEqual(packing.pack(x, 4, "token").scale.shape, (1, 1, 64, 2))
        self.assertEqual(packing.pack(x, 4, "channel").scale.shape, (1, 1, 1, 128))

    def test_budget_formula(self):
        L = 2633
        m4 = packing.kv_budget_bytes(L, 28, 2, 128, 4)
        self.assertEqual(m4, 2 * 28 * 2 * 128 * ((L // 64) * (64 * 4 // 8 + 4) + 2 * (L % 64)))
        self.assertEqual(packing.kv_budget_bytes(L, 28, 2, 128, 16), 4 * 28 * 2 * 128 * L)
        d = {"n_layers": 28, "n_kv_heads": 2, "head_dim": 128}
        for shared in (True, False):
            N = C.eviction_count(m4, d, L, shared)
            per_tok = 28 * 1024 + 4 * (1 if shared else 28)
            self.assertLessEqual(N * per_tok, m4)
            self.assertGreater((N + 1) * per_tok, m4)
        N = C.hybrid_count(m4, d, L)
        self.assertLessEqual(int(C.hybrid_bytes(torch.tensor(N), L, d)), m4)
        self.assertTrue(N == L or int(C.hybrid_bytes(torch.tensor(N + 1), L, d)) > m4)


def tiny_qwen():
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(0)
    cfg = Qwen2Config(num_hidden_layers=2, hidden_size=128, num_attention_heads=4, num_key_value_heads=2,
                      head_dim=64, intermediate_size=128, vocab_size=1000, max_position_embeddings=4096,
                      attn_implementation="sdpa")
    return Qwen2ForCausalLM(cfg).eval().requires_grad_(False)


class TestKVCache(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = tiny_qwen()
        cls.d = C.dims(cls.model)
        g = torch.Generator().manual_seed(1)
        cls.ctx = torch.randint(0, 1000, (1, 600), generator=g)
        cls.q = torch.randint(0, 1000, (1, 12), generator=g)
        from transformers import DynamicCache
        cls.cache = DynamicCache()
        with torch.no_grad():
            cls.model(input_ids=cls.ctx, past_key_values=cls.cache, use_cache=True)
        cls.K, cls.V = C.snapshot(cls.cache)

    def suffix_logits(self, comp):
        cache = comp.new_cache()
        n = self.q.shape[1]
        with torch.no_grad():
            return self.model(input_ids=self.q, past_key_values=cache, use_cache=True,
                              position_ids=torch.arange(comp.L_abs, comp.L_abs + n)[None],
                              cache_position=torch.arange(comp.L_phys, comp.L_phys + n), logits_to_keep=n).logits

    def test_eviction_keeps_absolute_positions(self):
        """Evicted cache with explicit positions == full cache whose evicted columns are masked (2-D mask)."""
        L = 600
        keep = C.sink_recent_positions(L, 100, torch.device("cpu"))
        comp = C.Compressed("t", [k.index_select(2, keep) for k in self.K], [v.index_select(2, keep) for v in self.V],
                            100, L, 0, {}, kept=[keep] * 2)
        got = self.suffix_logits(comp)
        mask = torch.zeros(1, L + self.q.shape[1], dtype=torch.long)
        mask[0, keep] = 1
        mask[0, L:] = 1
        with torch.no_grad():
            ref = self.model(input_ids=self.q, past_key_values=C.clone_cache(self.cache), use_cache=True,
                             attention_mask=mask, logits_to_keep=self.q.shape[1]).logits
        self.assertLess((got - ref).abs().max().item(), 1e-4)
        full = self.suffix_logits(C.build_fp16(self.K, self.V, L))
        self.assertGreater((got - full).abs().max().item(), 1e-4)       # eviction did change something

    def test_keep_all_reproduces_reference(self):
        keep = [torch.arange(600)] * 2
        comp = C.Compressed("t", [k.index_select(2, p) for k, p in zip(self.K, keep)],
                            [v.index_select(2, p) for v, p in zip(self.V, keep)], 600, 600, 0, {}, kept=keep)
        ref = self.suffix_logits(C.build_fp16(self.K, self.V, 600))
        self.assertLess((self.suffix_logits(comp) - ref).abs().max().item(), 1e-5)

    def test_policies_respect_budget(self):
        L = 600
        budget = packing.kv_budget_bytes(L, **{k: self.d[k] for k in ("n_layers", "n_kv_heads", "head_dim")}, bits=4)
        scores = C.question_scores(self.model, self.cache, self.q[0].tolist(), L)
        self.assertEqual(len(scores), 2)
        self.assertEqual(scores[0].shape, (L,))
        self.assertLessEqual(scores[0].sum().item(), 4 * self.q.shape[1] + 1e-3)
        self.assertEqual(self.cache.layers[0].keys.shape[2], L)        # scoring used a copy
        kivi = C.build_quant("int4_kivi", self.K, self.V, L, self.d)
        self.assertEqual(kivi.context_bytes, budget)
        tokw = C.build_quant("int4_tokenwise", self.K, self.V, L, self.d)
        self.assertEqual(tokw.context_bytes, budget)
        for pol in ("evict_sink_recent", "evict_qaware"):
            comp = C.build_eviction(pol, self.K, self.V, L, budget, self.d, scores)
            self.assertLessEqual(comp.context_bytes, budget)
            for kept in comp.kept:
                self.assertTrue(set(range(8)) <= set(kept.tolist()))
                self.assertTrue(set(range(L - 64, L)) <= set(kept.tolist()))
        hyb = C.build_hybrid(self.K, self.V, L, budget, self.d, scores)
        self.assertLessEqual(hyb.context_bytes, budget)
        self.assertEqual(hyb.L_phys, L)
        for kept, kw, k in zip(hyb.kept, hyb.keys, self.K):
            self.assertTrue(torch.equal(kw[:, :, kept], k[:, :, kept]))   # FP16-selected rows untouched

    def test_decode_time_group_quantization(self):
        comp = C.build_quant("int4_kivi", self.K, self.V, 600, self.d)
        cache = comp.new_cache()
        q = dict(comp.quant)
        self.assertEqual(q["q_upto"], 576)
        extra = torch.randint(0, 1000, (1, 70))
        with torch.no_grad():
            self.model(input_ids=extra, past_key_values=cache, use_cache=True,
                       position_ids=torch.arange(600, 670)[None], cache_position=torch.arange(600, 670))
        C.quantize_completed_groups(cache, q)
        self.assertEqual(q["q_upto"], 640)
        self.assertEqual(q["decode_groups_quantized"], 1)
        self.assertEqual(comp.quant["q_upto"], 576)                      # snapshot state untouched


class TestPrompts(unittest.TestCase):
    def test_extractor(self):
        self.assertEqual(extract_code("The code is 26836."), "26836")
        self.assertIsNone(extract_code("123456"))
        self.assertEqual(extract_code("x 123456 then 00042"), "00042")

    def test_split_with_real_tokenizer(self):
        try:
            from common.models import load_tokenizer
            tok = load_tokenizer("target")
        except Exception as exc:  # offline / no lock file
            self.skipTest(f"tokenizer unavailable: {exc}")
        from common.io import DATA, read_jsonl
        from task2_attention.kv.prompts import build
        cases = read_jsonl(DATA / "kv_retrieval" / "kv_retrieval_cases.jsonl.gz")
        for case in cases[::45]:
            P = build(case, tok)
            self.assertTrue(P["question_text"].startswith("QUESTION_BEGIN"))
            self.assertEqual(P["ctx_ids"] + P["q_ids"], P["ids"])
            self.assertIn(case["code"], tok.decode([P["ids"][i] for i in P["evidence_tokens"]]))
            self.assertNotIn(case["code"], tok.decode(P["q_ids"]))


if __name__ == "__main__":
    unittest.main()
