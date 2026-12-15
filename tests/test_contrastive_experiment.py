import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.contrastive_steering import PROTOCOL_PATH, aggregate_scores, semantic_gate
from experiments.search_steering import DISCOVERY, HELD_OUT
from experiments.confirm_candidate import PROMPTS
from experiments.run_latent_steering import build_parser


class ContrastiveExperimentTests(unittest.TestCase):
    def test_domain_score_uses_every_reference_not_best_match(self):
        result = aggregate_scores({"medical": [1., 0., 0., 0.], "sports": [0.4] * 4,
                                   "technology": [0.1] * 4, "politics": [0.2] * 4})
        self.assertEqual(result["medical_cosine"], 0.25)
        self.assertAlmostEqual(result["medical_margin"], -0.15)
        self.assertEqual(result["predicted_domain"], "sports")

    def test_margin_gain_alone_is_not_success(self):
        target = {"evaluation": {"medical_cosine": 0.3, "medical_margin": 0.2, "predicted_domain": "medical"}}
        control = {"evaluation": {"medical_cosine": 0.4, "medical_margin": 0.0}}
        self.assertFalse(semantic_gate(target, [control]))
        control["evaluation"]["medical_cosine"] = 0.1
        self.assertTrue(semantic_gate(target, [control]))
        self.assertFalse(semantic_gate(target, [control, target]))

    def test_steering_examples_and_evaluation_examples_are_disjoint(self):
        protocol = json.loads(PROTOCOL_PATH.read_text())
        steering = {text for group in protocol["steering"].values() for text in group}
        references = {text for group in protocol["evaluation_references"].values() for text in group}
        sanity = {row["text"] for row in protocol["sanity_examples"]}
        self.assertFalse(steering & references)
        self.assertFalse(sanity & references)
        self.assertFalse(sanity & steering)
        self.assertEqual({len(group) for group in protocol["evaluation_references"].values()}, {4})

    def test_new_validation_prompts_have_not_been_used_in_previous_searches(self):
        protocol = json.loads(PROTOCOL_PATH.read_text())
        previous = set(DISCOVERY) | set(HELD_OUT) | set(PROMPTS) | set(protocol["discovery_prompts"])
        self.assertFalse(previous & set(protocol["held_out_prompts"]))

    def test_cli_exposes_contrastive_examples_and_early_injection(self):
        args = build_parser().parse_args(["--steering-direction", "contrastive", "--target-examples", "medical one", "medical two",
                                          "--contrast-examples", "neutral one", "--injection-steps", "8"])
        self.assertEqual(args.target_examples, ["medical one", "medical two"])
        self.assertEqual(args.contrast_examples, ["neutral one"])
        self.assertEqual(args.injection_steps, 8)


if __name__ == "__main__":
    unittest.main()
