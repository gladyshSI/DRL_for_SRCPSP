"""Run from the project root: python -m unittest tests.test_srl_matching."""

import itertools
import unittest
from unittest.mock import patch

import torch

from engines.link_value_train_coaml import assignment_oracle
from rl.matching_adapter import solve_progress_matching


class ProgressMatchingTests(unittest.TestCase):
    def setUp(self):
        self.src = torch.tensor([10, 10, 20, 20])
        self.dst = torch.tensor([30, 40, 30, 40])

    def assert_feasible(self, src, dst, action):
        self.assertTrue(((action == 0) | (action == 1)).all().item())
        selected = action.bool()
        self.assertGreater(int(selected.sum()), 0)
        for endpoint in (src, dst):
            self.assertEqual(endpoint[selected].unique().numel(), int(selected.sum()))

    def test_positive_matching_reuses_legacy_result(self):
        theta = torch.tensor([5.0, 1.0, 2.0, 4.0])
        with patch("rl.matching_adapter.assignment_oracle", wraps=assignment_oracle) as oracle:
            action = solve_progress_matching(self.src, self.dst, theta)
            oracle.assert_called_once_with(self.src, self.dst, theta)
        torch.testing.assert_close(action, torch.tensor([1.0, 0.0, 0.0, 1.0]))

    def test_negative_scores_select_best_singleton(self):
        theta = torch.tensor([-3.0, -1.0, -4.0, -2.0])
        self.assertFalse(assignment_oracle(self.src, self.dst, theta).any().item())
        action = solve_progress_matching(self.src, self.dst, theta)
        torch.testing.assert_close(action, torch.tensor([0.0, 1.0, 0.0, 0.0]))

    def test_partial_idle(self):
        action = solve_progress_matching(
            self.src, self.dst, torch.tensor([5.0, -1.0, -2.0, -3.0])
        )
        torch.testing.assert_close(action, torch.tensor([1.0, 0.0, 0.0, 0.0]))

    def test_zero_scores_make_progress(self):
        action = solve_progress_matching(self.src, self.dst, torch.zeros(4))
        self.assert_feasible(self.src, self.dst, action)

    def test_fallback_tie_uses_first_input_position(self):
        action = solve_progress_matching(
            self.src, self.dst, torch.tensor([-2.0, -1.0, -1.0, -3.0])
        )
        torch.testing.assert_close(action, torch.tensor([0.0, 1.0, 0.0, 0.0]))

    def test_pair_order_for_all_permutations(self):
        for scores in ([5.0, 1.0, 2.0, 4.0], [-3.0, -1.0, -4.0, -2.0]):
            theta = torch.tensor(scores)
            expected = solve_progress_matching(self.src, self.dst, theta)
            for order in itertools.permutations(range(4)):
                permutation = torch.tensor(order)
                action = solve_progress_matching(
                    self.src[permutation], self.dst[permutation], theta[permutation]
                )
                torch.testing.assert_close(action, expected[permutation])

    def test_exhaustive_small_matching_optimality(self):
        for n_machines, n_jobs in ((1, 1), (1, 3), (3, 1), (2, 2), (2, 3)):
            src = torch.arange(n_machines).repeat_interleave(n_jobs)
            dst = torch.arange(n_jobs).repeat(n_machines)
            feasible = []
            for bits in itertools.product((0.0, 1.0), repeat=src.numel()):
                candidate = torch.tensor(bits)
                selected = candidate.bool()
                count = int(selected.sum())
                if count and src[selected].unique().numel() == count and dst[selected].unique().numel() == count:
                    feasible.append(candidate)
            matchings = torch.stack(feasible)
            for scores in itertools.product((-1.0, 0.0, 1.0), repeat=src.numel()):
                theta = torch.tensor(scores)
                action = solve_progress_matching(src, dst, theta)
                self.assert_feasible(src, dst, action)
                self.assertEqual(float(action @ theta), float((matchings @ theta).max()))

    def test_dtype_device_gradients_and_input_ownership(self):
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device, dtype in itertools.product(devices, (torch.float16, torch.float32, torch.float64)):
            src, dst = self.src.to(device), self.dst.to(device)
            theta = torch.tensor([-3.0, -1.0, -4.0, -2.0], dtype=dtype, device=device, requires_grad=True)
            originals = [t.clone() for t in (src, dst, theta)]
            action = solve_progress_matching(src, dst, theta)
            self.assertEqual(action.dtype, dtype)
            self.assertEqual(action.device, theta.device)
            self.assertFalse(action.requires_grad)
            for value, original in zip((src, dst, theta), originals):
                torch.testing.assert_close(value, original)

    def test_invalid_inputs(self):
        cases = [
            (self.src[:, None], self.dst, torch.ones(4), ValueError),
            (self.src, self.dst[:2], torch.ones(4), ValueError),
            (self.src[:0], self.dst[:0], torch.ones(0), ValueError),
            (self.src.float(), self.dst, torch.ones(4), TypeError),
            (self.src, self.dst, torch.ones(4, dtype=torch.long), TypeError),
            (self.src, torch.tensor([30, 30, 40, 40]), torch.ones(4), ValueError),
            (self.src[:3], self.dst[:3], torch.ones(3), ValueError),
        ]
        for value in (float("nan"), float("inf"), -float("inf")):
            cases.append((self.src, self.dst, torch.tensor([value, 1.0, 2.0, 3.0]), ValueError))
        for src, dst, theta, error in cases:
            with self.subTest(src=src, dst=dst, theta=theta):
                with self.assertRaises(error):
                    solve_progress_matching(src, dst, theta)


if __name__ == "__main__":
    unittest.main()
