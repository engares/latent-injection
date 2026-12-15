from pathlib import Path
import sys
import unittest
from unittest.mock import Mock
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from experiments.compare_steering import evaluate_continuation, add_control_deltas


class ComparisonTests(unittest.TestCase):
    def test_independent_score_uses_masked_mean_and_two_references(self):
        tokenizer = Mock(return_value={"input_ids": torch.ones(3, 2, dtype=torch.long),
                                       "attention_mask": torch.tensor([[1, 0]] * 3)})
        model = Mock(return_value=SimpleNamespace(last_hidden_state=torch.tensor(
            [[[1., 0.], [99., 99.]], [[1., 0.], [99., 99.]], [[0., 1.], [99., 99.]]])))
        scores = evaluate_continuation("continuation", model, tokenizer, ["target", "other"], "cpu")
        self.assertEqual(scores, {"target_cosine": 1., "alternative_cosine": 0., "topic_margin": 1.})
        self.assertEqual(tokenizer.call_args[0][0], ["continuation", "target", "other"])

    def test_empty_continuation_has_no_score(self):
        self.assertIsNone(evaluate_continuation(" ", None, None, [], "cpu")["topic_margin"])

    def test_deltas_match_prompt_and_pooling_and_keep_missing_scores(self):
        records = []
        for prompt in ("a", "b"):
            for pooling in ("cls", "mean"):
                for name, value in (("baseline", 0.1), ("random", 0.2), ("alternative", 0.3), ("static", 0.4)):
                    offset = 10 if prompt == "b" else 0
                    records.append({"condition": name, "config": {"prompt": prompt, "pooling": pooling},
                                    "evaluation": {"topic_margin": value + offset, "target_cosine": value + offset}})
        add_control_deltas(records)
        for row in records:
            if row["condition"] == "static":
                self.assertAlmostEqual(row["margin_delta"]["baseline"], 0.3)
                self.assertAlmostEqual(row["target_cosine_delta"]["alternative"], 0.1)
        records[-1]["evaluation"] = {"topic_margin": None, "target_cosine": None}
        add_control_deltas(records)
        self.assertIsNone(records[-1]["margin_delta"]["baseline"])


if __name__ == "__main__":
    unittest.main()
