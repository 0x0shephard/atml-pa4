"""Task 3 unit tests (CPU, tiny random models, no downloads): python -m unittest tests.test_task3 -v"""
import math
import random
import unittest

import torch

from task3_specdec import markov_check as mc
from task3_specdec.align_metrics import divergences, pos_bin
from task3_specdec.banks import bank_positions
from task3_specdec.data import extract_math_answer, math_correct, short_scores, tiny_model
from task3_specdec.distill import Schedule, forward_kl, next_category
from task3_specdec.sampler import (accept_reject, finalize_round, positive_residual, speculative_generate,
                                   target_only_generate)
from task3_specdec.spec_eval import break_even_alpha, predicted_speedup

VOCAB = 1000


def tiny_pair():
    return tiny_model(1, VOCAB).eval(), tiny_model(2, VOCAB).eval()


class TestAcceptanceMath(unittest.TestCase):
    def test_identical_distributions_always_accept_and_bonus(self):
        g = torch.Generator().manual_seed(0)
        p = torch.softmax(torch.randn(500, 4, 7, dtype=torch.float64), -1)
        d = torch.multinomial(p[:, :3].reshape(-1, 7), 1).reshape(500, 3)
        n, _, bonus = accept_reject(p, p[:, :3], d, g)
        self.assertTrue(bool((n == 3).all()) and bool(bonus.all()))

    def test_disjoint_support_always_rejects_into_residual(self):
        g = torch.Generator().manual_seed(0)
        p = torch.tensor([[[0.5, 0.5, 0.0], [0.5, 0.5, 0.0]]]).repeat(200, 1, 1)
        q = torch.tensor([[[0.0, 0.0, 1.0]]]).repeat(200, 1, 1)
        n, nxt, bonus = accept_reject(p, q, torch.full((200, 1), 2), g)
        self.assertTrue(bool((n == 0).all()) and not bool(bonus.any()) and bool((nxt < 2).all()))

    def test_positive_residual(self):
        p, q = torch.tensor([[0.5, 0.3, 0.2]]), torch.tensor([[0.2, 0.5, 0.3]])
        r = positive_residual(p, q)
        self.assertTrue(torch.allclose(r, torch.tensor([[1.0, 0.0, 0.0]])))
        self.assertTrue(torch.allclose(positive_residual(p, p), p))   # zero-mass fallback

    def test_finalize_round(self):
        self.assertEqual(finalize_round([1, 2, 3], 3, 4, 10, set()), ([1, 2, 3, 4], None))
        self.assertEqual(finalize_round([1, 9, 3], 3, 4, 10, {9}), ([1, 9], "eos"))
        self.assertEqual(finalize_round([1, 2, 3], 3, 4, 2, set()), ([1, 2], "length"))
        self.assertEqual(finalize_round([1, 2, 3], 1, 9, 5, {9}), ([1, 9], "eos"))


class TestMarkov(unittest.TestCase):
    def test_chi_square_100k_and_negative_control(self):
        res = mc.run_toy(mc.N_SAMPLES)
        for name, run in res["runs"].items():
            self.assertGreaterEqual(run["min_expected"], 10, name)
            if "pass" in run:
                self.assertTrue(run["pass"], f"{name} p={run['p_value']}")
            if "rejected" in run:
                self.assertTrue(run["rejected"], f"{name} p={run['p_value']}")
        self.assertTrue(res["all_pass"])
        self.assertEqual(len(res["runs"]["spec_gamma2"]["table"]), 27)

    def test_hf_tiny_joint_law(self):
        res = mc.run_hf_tiny(800)
        self.assertTrue(res["pass"], res["p_value"])


class TestHFSampler(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.target, cls.draft = tiny_pair()
        cls.prompt = list(range(20, 50))

    def gen(self, seed=0):
        return torch.Generator().manual_seed(seed)

    def test_cache_suite(self):
        res = mc.cache_suite(self.target, self.draft, self.prompt, 1e-4)
        self.assertTrue(res["all_pass"], res)

    def test_budget_truncation_and_variable_gamma(self):
        for gamma in (1, 2, 3, 5, 9, lambda r, rem: 1 + r % 3):
            out = speculative_generate(self.target, self.draft, self.prompt, gamma, 7, set(), self.gen(), timing=True)
            self.assertEqual(len(out.tokens), 7)
            self.assertEqual(out.stop_reason, "length")
            self.assertEqual(sum(r["emitted"] for r in out.rounds), 7)
            self.assertEqual(out.target_passes, len(out.rounds))
            for r in out.rounds:
                self.assertLessEqual(r["accepted"], r["proposed"])
                self.assertEqual(r["emitted"] + r["truncated"], r["accepted"] + 1)
            parts = sum(out.timing[k] for k in ("prefill", "draft", "verify", "accept", "cache", "host_overhead"))
            self.assertAlmostEqual(parts, out.timing["total"], places=6)

    def test_eos_mid_round(self):
        eos = set(range(0, 400))           # frequent EOS so it lands inside accepted blocks
        for seed in range(10):
            for fn in ("spec", "target"):
                out = (speculative_generate(self.target, self.draft, self.prompt, 4, 30, eos, self.gen(seed))
                       if fn == "spec" else target_only_generate(self.target, self.prompt, 30, eos, self.gen(seed)))
                self.assertTrue(all(t not in eos for t in out.tokens[:-1]))
                self.assertEqual(out.stop_reason == "eos", out.tokens[-1] in eos)

    def test_determinism(self):
        a = speculative_generate(self.target, self.draft, self.prompt, 3, 12, set(), self.gen(5)).tokens
        b = speculative_generate(self.target, self.draft, self.prompt, 3, 12, set(), self.gen(5)).tokens
        self.assertEqual(a, b)

    def test_one_token_prompt(self):
        out = speculative_generate(self.target, self.draft, [7], 2, 5, set(), self.gen())
        self.assertEqual(len(out.tokens), 5)


class TestDistillPieces(unittest.TestCase):
    def test_schedule_round_robin(self):
        pool = {"math": [{"id": i} for i in range(5)], "short": [{"id": 10 + i} for i in range(3)]}
        s1, s2 = Schedule(pool), Schedule(pool)
        draws = [s1.next("short")[1]["id"] for _ in range(7)]
        self.assertEqual(draws, [s2.next("short")[1]["id"] for _ in range(7)])
        self.assertEqual(sorted(draws[:3]), [10, 11, 12])
        self.assertEqual(draws[3:6], draws[:3])

    def test_next_category(self):
        q = {"math": 30, "short": 10}
        self.assertEqual(next_category({"math": 0, "short": 0}, q), "math")
        self.assertEqual(next_category({"math": 12, "short": 3}, q), "short")
        self.assertEqual(next_category({"math": 30, "short": 2}, q), "short")
        self.assertIsNone(next_category({"math": 30, "short": 10}, q))

    def test_forward_kl(self):
        t, s = torch.randn(5, 11), torch.randn(5, 11)
        t_logp = torch.log_softmax(t, -1)
        ref = torch.nn.functional.kl_div(torch.log_softmax(s, -1), t_logp, log_target=True, reduction="none").sum(-1)
        self.assertTrue(torch.allclose(forward_kl(t_logp, s), ref, atol=1e-6))
        self.assertTrue(torch.allclose(forward_kl(t_logp, t), torch.zeros(5), atol=1e-6))


class TestMetricsAndCostModel(unittest.TestCase):
    def test_divergences(self):
        p, q = torch.randn(6, 9), torch.randn(6, 9)
        d = divergences(p, q)
        overlap = torch.minimum(torch.softmax(p, -1), torch.softmax(q, -1)).sum(-1)
        self.assertTrue(torch.allclose(1 - d["tv"], overlap, atol=1e-6))
        self.assertTrue(bool((d["fkl"] >= -1e-6).all() and (d["rkl"] >= -1e-6).all()))
        self.assertEqual(pos_bin(1), "[1,16]")
        self.assertEqual(pos_bin(65), "[65,192]")

    def test_bank_positions_match_course_rule(self):
        for length in (5, 40, 192):
            rng = random.Random("PA4-banks-v1:6304:GSM8K-0003:teacher")
            ref = []
            for lo, hi, n in [(1, 16, 8), (17, 32, 8), (33, 64, 16), (65, 192, 16)]:
                c = list(range(lo, min(hi, length) + 1))
                ref.extend(sorted(rng.sample(c, min(n, len(c)))))
            self.assertEqual(bank_positions("GSM8K-0003", "teacher", length), ref)

    def test_cost_model(self):
        self.assertEqual(break_even_alpha(4, 0.1, 0.5), 0.0)
        self.assertIsNone(break_even_alpha(2, 1.0, 1.5))
        a = break_even_alpha(4, 0.3, 1.2)
        self.assertAlmostEqual(1 + sum(a ** j for j in range(1, 5)), 4 * 0.3 + 1.2, places=6)
        self.assertAlmostEqual(predicted_speedup(1.0, 4, 0.0, 1.0), 5.0)
        self.assertTrue(math.isclose(predicted_speedup(0.0, 2, 0.5, 1.0), 0.5))


class TestScoring(unittest.TestCase):
    def test_math(self):
        self.assertEqual(extract_math_answer("so 3+4 = 7. The answer is $1,250."), "1250")
        self.assertEqual(extract_math_answer("x = \\boxed{18} done 3"), "18")
        self.assertTrue(math_correct("#### 18.0", "18")["correct"])
        self.assertFalse(math_correct("no numbers", "18")["extractable"])

    def test_short(self):
        row = {"family": 0, "answer": "May"}
        self.assertTrue(short_scores(" May.", row)["correct"])
        self.assertFalse(short_scores("The month is May", row)["format_compliant"])
        self.assertTrue(short_scores("The month is May", row)["contains_answer"])
        self.assertTrue(short_scores("DE", {"family": 2, "answer": "DE"})["format_compliant"])


if __name__ == "__main__":
    unittest.main()
