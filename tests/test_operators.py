import unittest
import torch
from latent_injection.operators import OPERATORS, intervene


class OperatorTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.hidden = torch.randn(2, 32)
        self.direction = torch.randn(2, 32)

    def test_matched_distance_and_no_mutation(self):
        before = self.hidden.clone()
        for operator in OPERATORS:
            with self.subTest(operator=operator):
                changed = intervene(self.hidden, self.direction, .4, operator)
                distance = (changed - self.hidden).norm(dim=-1) / self.hidden.norm(dim=-1)
                self.assertTrue(torch.allclose(distance, torch.full((2,), .4), atol=1e-6))
                self.assertTrue(torch.equal(before, self.hidden))
                self.assertTrue(torch.equal(intervene(self.hidden, self.direction, 0, operator), self.hidden))

    def test_angular_preserves_norm(self):
        changed = intervene(self.hidden, self.direction, .8, "angular")
        self.assertTrue(torch.allclose(changed.norm(dim=-1), self.hidden.norm(dim=-1), atol=1e-6))

    def test_degenerate_directions_are_finite(self):
        for operator in OPERATORS:
            for vector in (torch.zeros_like(self.hidden), self.hidden):
                self.assertTrue(torch.isfinite(intervene(self.hidden, vector, .5, operator)).all())

    def test_invalid_budget_rejected(self):
        for strength in (-.1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                intervene(self.hidden, self.direction, strength, "angular")
