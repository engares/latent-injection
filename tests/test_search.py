from pathlib import Path
import sys
import unittest
from copy import deepcopy

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.search_steering import DISCOVERY, HELD_OUT, beats_controls, passes_baseline, text_metrics


class SearchCriteriaTests(unittest.TestCase):
    def setUp(self):
        self.baseline = {"evaluation": {"target_cosine": 0.1, "topic_margin": 0.05}, "perplexity": 10.0}
        self.candidate = {"evaluation": {"target_cosine": 0.4, "topic_margin": 0.3}, "perplexity": 20.0,
                          "text_metrics": text_metrics("The doctor treated patients at the hospital after diagnosing a disease.")}

    def test_candidate_must_improve_absolute_target_not_just_margin(self):
        self.assertTrue(passes_baseline(self.candidate, self.baseline))
        candidate = deepcopy(self.candidate)
        candidate["evaluation"]["target_cosine"] = 0.09
        self.assertFalse(passes_baseline(candidate, self.baseline))

    def test_repeated_medical_words_do_not_pass_as_semantic_steering(self):
        candidate = deepcopy(self.candidate)
        candidate["text_metrics"] = text_metrics("doctor hospital patient " * 20)
        self.assertFalse(passes_baseline(candidate, self.baseline))

    def test_empty_or_degraded_outputs_do_not_pass(self):
        for change in ({"text_metrics": text_metrics("")}, {"perplexity": 1000},
                       {"evaluation": {"target_cosine": None, "topic_margin": None}}):
            with self.subTest(change=change):
                candidate = deepcopy(self.candidate)
                candidate.update(change)
                self.assertFalse(passes_baseline(candidate, self.baseline))

    def test_candidate_must_beat_every_control_in_both_scores(self):
        self.assertTrue(beats_controls(self.candidate, [self.baseline]))
        self.assertFalse(beats_controls(self.candidate, [self.baseline, self.candidate]))
        self.assertFalse(beats_controls(self.candidate, [
            {"evaluation": {"target_cosine": 0.5, "topic_margin": 0.0}}]))

    def test_discovery_and_validation_prompts_are_disjoint(self):
        self.assertFalse(set(DISCOVERY) & set(HELD_OUT))


if __name__ == "__main__":
    unittest.main()
