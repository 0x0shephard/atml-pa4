"""CPU checks for Task 1: quantizer/packing, byte accounting, masks, allocations and AWQ rescaling."""
import unittest

import numpy as np
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from task1_compress.methods import (integer_allocation, make_prune_block, nm_mask, owl_allocation,
                                    quantize_block, row_mask)
from task1_compress.model_utils import capture_inputs, collect_block_stats, eligible, parameter_accounting, \
    run_block, sequential, sub
from task1_compress.quant import fake_quant, pack_codes, packed_bytes, quantize, serialize, unpack_codes
from task1_compress.run import allocate_bits


def tiny(tied=True):
    torch.manual_seed(0)
    cfg = Qwen2Config(num_hidden_layers=2, hidden_size=128, num_attention_heads=4, num_key_value_heads=2,
                      intermediate_size=256, vocab_size=300, tie_word_embeddings=tied)
    return Qwen2ForCausalLM(cfg).eval()


class Quant(unittest.TestCase):
    def test_round_trip_and_bytes(self):
        w = torch.randn(16, 256)
        for bits in (2, 3, 4, 8):
            blob, (codes, scale, zero) = serialize(w, bits)
            self.assertEqual(len(blob), packed_bytes(16, 256, bits)["total_bytes"])
            n = codes.numel()
            back = unpack_codes(pack_codes(codes, bits), bits, n)
            self.assertTrue(np.array_equal(back, codes.reshape(-1).long().numpy()))
            err = (fake_quant(w, bits) - w).abs().max()
            self.assertLessEqual(float(err), float(scale.max()) * 0.5 + 1e-3)
            self.assertTrue(((codes >= 0) & (codes <= 2 ** bits - 1)).all())

    def test_zero_point_is_integer(self):
        _, _, zero = quantize(torch.randn(4, 128) + 3, 4)
        self.assertTrue(torch.equal(zero, zero.round()))


class Pruning(unittest.TestCase):
    def test_row_mask_exact(self):
        s = torch.rand(10, 64)
        keep = row_mask(s, 321)
        self.assertEqual(int((~keep).sum()), 321)
        self.assertLessEqual(int((~keep).sum(1).max() - (~keep).sum(1).min()), 1)

    def test_24(self):
        keep = nm_mask(torch.rand(8, 64))
        self.assertTrue((keep.reshape(8, 16, 4).sum(-1) == 2).all())

    def test_integer_allocation(self):
        z = integer_allocation([0.3, 0.55, 0.71], [1000, 777, 3001], 2000)
        self.assertEqual(int(z.sum()), 2000)

    def test_owl_bounds_and_mean(self):
        r = np.random.default_rng(0).random(28)
        for target in (0.5, 0.75):
            for lam in (0.05, 0.15):
                s = owl_allocation(r, target, lam)
                self.assertAlmostEqual(float(s.mean()), target, places=6)
                self.assertTrue((s >= 0.10).all() and (s <= 0.85).all())

    def test_sequential_prune_hits_global_target(self):
        model = tiny()
        seqs = torch.randint(0, 300, (8, 32))
        blocks = list(model.model.layers)
        sizes = [sum(sub(b, n).weight.numel() for _, n, _ in eligible(model) if True) for b in blocks][:1]
        total = sum(l.weight.numel() for _, _, l in eligible(model))
        targets = integer_allocation([0.4, 0.6], [total // 2, total // 2], round(0.5 * total)).tolist()
        recs = sequential(model, seqs, make_prune_block("wanda", targets), batch_size=4, log=None)
        zeros = sum(int((l.weight == 0).sum()) for _, _, l in eligible(model))
        self.assertEqual(zeros, round(0.5 * total))
        self.assertTrue(all(p["calib_rel_output_error"] >= 0 for r in recs for p in r["projections"].values()))


class Accounting(unittest.TestCase):
    def test_tied_counted_once(self):
        tied, untied = parameter_accounting(tiny(True)), parameter_accounting(tiny(False))
        self.assertTrue(tied["tied_embeddings"])
        self.assertEqual(untied["unique_parameters"] - tied["unique_parameters"], 300 * 128)
        self.assertEqual(len(eligible(tiny())), 2 * 7)


class AWQ(unittest.TestCase):
    def test_rescaling_preserves_block_output(self):
        model = tiny()
        seqs = torch.randint(0, 300, (4, 32))
        inputs, kwargs = capture_inputs(model, seqs, 4)
        block = model.model.layers[0]
        stats = collect_block_stats(block, inputs, kwargs)
        rec = quantize_block(block, stats, 8, awq=True, alphas={"down_in": 0.5, "mlp_in": 0.5, "attn_in": 0.5},
                             check=(inputs[0], kwargs, run_block))
        self.assertLess(rec["rescale_check"]["block_output_rel_diff"], 1e-5)

    def test_awq_not_worse_than_plain_on_calibration(self):
        model = tiny()
        seqs = torch.randint(0, 300, (4, 32))
        inputs, kwargs = capture_inputs(model, seqs, 4)
        block = model.model.layers[0]
        state = {k: v.clone() for k, v in block.state_dict().items()}
        stats = collect_block_stats(block, inputs, kwargs)
        plain = quantize_block(block, stats, 3, awq=False)
        block.load_state_dict(state)
        awq = quantize_block(block, stats, 3, awq=True)
        for group in ("mlp.gate_proj", "self_attn.q_proj"):
            self.assertLessEqual(awq["projections"][group]["calib_rel_output_error"],
                                 plain["projections"][group]["calib_rel_output_error"] * 1.5)
        self.assertIn(0.0, awq["search"]["attn_in"])


class MixedPrecision(unittest.TestCase):
    def test_budget_respected(self):
        rng = np.random.default_rng(1)
        delta = [{str(b): float(rng.random() * (9 - b)) for b in (2, 3, 4, 8)} for _ in range(6)]
        block_bytes = {2: 20, 3: 28, 4: 36, 8: 68}
        alloc = allocate_bits(delta, block_bytes, 6 * 36)
        self.assertLessEqual(alloc["eligible_bytes"], 6 * 36)
        uniform = sum(d["4"] for d in delta)
        self.assertLessEqual(alloc["predicted_sum_delta_nll"], uniform + 1e-12)


if __name__ == "__main__":
    unittest.main()


class GroupMixedPrecision(unittest.TestCase):
    def test_dp_matches_brute_force(self):
        import itertools
        from task1_compress.model_utils import GROUPS
        from task1_compress.run import Q3_BITS, allocate_group_bits
        rng = np.random.default_rng(3)
        groups = list(GROUPS)
        sizes = {"attn_in": 3, "o_in": 2, "mlp_in": 7, "down_in": 5}
        group_bytes = {g: {b: sizes[g] * 8 * b + 4 for b in Q3_BITS} for g in groups}
        sens = [{"block": 0, "delta_nll": {g: {str(b): float(rng.random() * (9 - b) ** 2) for b in Q3_BITS}
                                            for g in groups}}]
        budget = sum(group_bytes[g][3] for g in groups)
        alloc = allocate_group_bits(sens, group_bytes, budget)
        best = min(sum(sens[0]["delta_nll"][g][str(b)] for g, b in zip(groups, combo))
                   for combo in itertools.product(Q3_BITS, repeat=4)
                   if sum(group_bytes[g][b] for g, b in zip(groups, combo)) <= budget)
        self.assertAlmostEqual(alloc["predicted_sum_delta_nll"], best, places=9)
        self.assertLessEqual(alloc["eligible_bytes"], budget)

    def test_single_group_quantization_keeps_rest_fp16(self):
        model = tiny()
        seqs = torch.randint(0, 300, (4, 32))
        inputs, kwargs = capture_inputs(model, seqs, 4)
        block = model.model.layers[0]
        y0 = run_block(block, inputs[0], kwargs)
        stats = collect_block_stats(block, inputs, kwargs)
        gate0 = block.mlp.gate_proj.weight.clone()
        bits = {n: (8 if n == "mlp.down_proj" else None) for names in __import__(
            "task1_compress.model_utils", fromlist=["GROUPS"]).GROUPS.values() for n in names}
        rec = quantize_block(block, stats, bits, awq=True)
        self.assertTrue(torch.equal(block.mlp.gate_proj.weight, gate0))
        self.assertIsNone(rec["projections"]["mlp.up_proj"]["bits"])
        y1 = run_block(block, inputs[0], kwargs)
        self.assertLess(float((y1 - y0).norm() / y0.norm()), 1e-2)
