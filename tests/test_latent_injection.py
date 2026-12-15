from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from torch import nn

try:
    from transformers import GPT2Config, GPT2LMHeadModel
except ImportError:
    from pytorch_transformers import GPT2Config, GPT2LMHeadModel

from latent_injection import (
    LayerSteeringHook,
    SteeringConfig,
    compute_alpha,
    normalize_steering_vector,
    run_latent_steering,
    _load_from_pretrained,
)
from latent_injection.core import _hidden_states, _compute_perplexity, pool_hidden_states
from dataclasses import replace
from types import SimpleNamespace


class ToyTokenizer:
    def __init__(self) -> None:
        tokens = [
            "<pad>",
            "<eos>",
            "cybersecurity",
            "telemetry",
            "indicates",
            "block",
            "suspicious",
            "login",
            "attempt",
            "network",
            "alert",
        ]
        self.token_to_id = {token: idx for idx, token in enumerate(tokens)}
        self.id_to_token = {idx: token for token, idx in self.token_to_id.items()}
        self.pad_token = "<pad>"
        self.eos_token = "<eos>"
        self.pad_token_id = self.token_to_id[self.pad_token]
        self.eos_token_id = self.token_to_id[self.eos_token]

    def __call__(self, text: str, return_tensors: str = "pt", truncation: bool = False):
        del return_tensors, truncation
        words = text.lower().replace(".", "").split()
        ids = [self.token_to_id.get(word, self.eos_token_id) for word in words]
        if not ids:
            ids = [self.eos_token_id]
        input_ids = torch.tensor([ids], dtype=torch.long)
        attention_mask = torch.ones_like(input_ids)
        return {"input_ids": input_ids, "attention_mask": attention_mask}

    def encode(self, text: str, return_tensors: str = "pt"):
        payload = self(text, return_tensors=return_tensors)
        return payload["input_ids"]

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        tokens = []
        for idx in ids:
            idx = int(idx)
            token = self.id_to_token[idx]
            if skip_special_tokens and token in {self.pad_token, self.eos_token}:
                continue
            tokens.append(token)
        return " ".join(tokens)


class ToyEncoderOutput:
    def __init__(self, last_hidden_state: torch.Tensor) -> None:
        self.last_hidden_state = last_hidden_state


class ToyEncoderModel(nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_size)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor = None) -> ToyEncoderOutput:
        del attention_mask
        return ToyEncoderOutput(self.embedding(input_ids))


class LatentInjectionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def small_pair(self):
        tokenizer = ToyTokenizer()
        generator = GPT2LMHeadModel(GPT2Config(
            len(tokenizer.token_to_id), n_positions=32, n_ctx=32,
            n_embd=16, n_layer=2, n_head=2,
        ))
        encoder = ToyEncoderModel(len(tokenizer.token_to_id), 16)
        config = SteeringConfig(prompt="cybersecurity telemetry indicates", target_text="block login",
                                injection_layer=1, max_new_tokens=3, device="cpu")
        return config, generator, tokenizer, encoder

    def test_invalid_configuration_rejected_before_model_access(self):
        config = SteeringConfig(prompt="hello", target_text="target")
        for overrides in ({"max_new_tokens": 0}, {"max_new_tokens": -1},
                          {"similarity_target": 0}, {"similarity_target": float("nan")},
                          {"alpha_max": -1}, {"target_text": " "}, {"update_interval": 0}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                run_latent_steering(replace(config, **overrides), None, None, None, None)

    def test_context_limit_and_dimension_mismatch(self):
        config, generator, tokenizer, encoder = self.small_pair()
        with self.assertRaisesRegex(ValueError, "context window"):
            run_latent_steering(replace(config, max_new_tokens=32), generator, tokenizer, encoder, tokenizer)
        with self.assertRaisesRegex(ValueError, "hidden sizes"):
            run_latent_steering(config, generator, tokenizer, ToyEncoderModel(11, 8), tokenizer)

    def test_hook_removed_when_initial_similarity_fails(self):
        config, generator, tokenizer, encoder = self.small_pair()
        layer = generator.transformer.h[1]
        with patch("latent_injection.core.semantic_similarity", side_effect=RuntimeError("failure")):
            with self.assertRaisesRegex(RuntimeError, "failure"):
                run_latent_steering(config, generator, tokenizer, encoder, tokenizer)
        self.assertEqual(len(layer._forward_hooks), 0)

    def test_eos_stops_generation(self):
        config, generator, tokenizer, encoder = self.small_pair()
        output = SimpleNamespace(logits=torch.zeros(1, 3, 11), hidden_states=(torch.zeros(1, 3, 16),))
        output.logits[:, -1, tokenizer.eos_token_id] = 100
        with patch("latent_injection.core._forward_with_hidden_states", return_value=output):
            result = run_latent_steering(config, generator, tokenizer, encoder, tokenizer)
        self.assertEqual(len(result.step_metrics), 1)
        self.assertEqual(result.continuation_text, "")
        self.assertIsNone(result.final_similarity)
        self.assertEqual(len(generator.transformer.h[1]._forward_hooks), 0)

    def test_feedback_uses_continuation_and_records_freshness(self):
        config, generator, tokenizer, encoder = self.small_pair()
        tokenizer.eos_token_id = None
        with patch("latent_injection.core.semantic_similarity", return_value=0.2) as similarity:
            result = run_latent_steering(replace(config, update_interval=2), generator, tokenizer, encoder, tokenizer)
        self.assertEqual([step.similarity_updated for step in result.step_metrics], [True, False, True])
        self.assertEqual(similarity.call_count, 3)  # initial prompt, step 2, final continuation
        self.assertEqual(similarity.call_args_list[0].args[2], config.prompt)
        self.assertEqual(similarity.call_args_list[1].args[2], " ".join(result.continuation_text.split()[:2]))
        self.assertEqual(similarity.call_args_list[-1].args[2], result.continuation_text)
        self.assertEqual(result.final_similarity, 0.2)

    def test_random_direction_is_reproducible(self):
        config, generator, tokenizer, encoder = self.small_pair()
        config = replace(config, alpha_mode="static", steering_direction="random", seed=42)
        first = run_latent_steering(config, generator, tokenizer, encoder, tokenizer)
        second = run_latent_steering(config, generator, tokenizer, encoder, tokenizer)
        self.assertEqual(first.generated_text, second.generated_text)
        self.assertEqual(first.final_hidden_state_last_token, second.final_hidden_state_last_token)

    def test_contrastive_direction_uses_difference_of_mean_embeddings(self):
        config, generator, tokenizer, encoder = self.small_pair()
        tokenizer.eos_token_id = None
        config = replace(config, alpha_mode="static", steering_direction="contrastive",
                         target_examples=["medical one", "medical two"],
                         contrast_examples=["neutral one", "neutral two"], injection_steps=1)
        vectors = {"medical one": torch.full((1, 16), 6.), "medical two": torch.full((1, 16), 2.),
                   "neutral one": torch.full((1, 16), 1.), "neutral two": torch.full((1, 16), 3.)}
        captured = []
        original = LayerSteeringHook.set_state

        def capture(hook, vector, alpha):
            captured.append(vector.clone())
            original(hook, vector, alpha)

        with patch("latent_injection.core.encode_text", side_effect=lambda model, tok, text, pool, dev: vectors[text]), \
             patch("latent_injection.core.semantic_similarity", return_value=0.2), \
             patch.object(LayerSteeringHook, "set_state", capture):
            result = run_latent_steering(config, generator, tokenizer, encoder, tokenizer)
        self.assertTrue(torch.equal(captured[0], torch.full((1, 16), 2.)))
        self.assertEqual([step.alpha for step in result.step_metrics], [0.5, 0., 0.])
        self.assertEqual(result.encoder_input_texts, config.target_examples)
        self.assertEqual(result.contrast_input_texts, config.contrast_examples)
        self.assertAlmostEqual(result.step_metrics[-1].latent_cosine, 1., places=5)

    def test_contrastive_configuration_requires_nonempty_examples(self):
        config = SteeringConfig(prompt="hello", target_text="target", steering_direction="contrastive")
        for overrides in ({}, {"contrast_examples": []}, {"contrast_examples": [" "]},
                          {"contrast_examples": ["neutral"], "target_examples": []},
                          {"contrast_examples": ["neutral"], "injection_steps": 0}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                run_latent_steering(replace(config, **overrides), None, None, None, None)

    def test_zero_contrastive_direction_rejected(self):
        config, generator, tokenizer, encoder = self.small_pair()
        config = replace(config, steering_direction="contrastive", contrast_examples=[config.target_text])
        with self.assertRaisesRegex(ValueError, "zero norm"):
            run_latent_steering(config, generator, tokenizer, encoder, tokenizer)
        self.assertEqual(len(generator.transformer.h[1]._forward_hooks), 0)

    def test_perplexity_scores_only_continuation(self):
        ids = torch.tensor([[0, 1, 2, 1]])
        logits = torch.tensor([[[100., -100., 0.], [0., 0., 2.], [0., 3., 0.], [0., 0., 0.]]])
        model = Mock(return_value=SimpleNamespace(logits=logits))
        expected = torch.nn.functional.cross_entropy(logits[:, 1:3].reshape(-1, 3), ids[:, 2:].reshape(-1)).exp().item()
        self.assertAlmostEqual(_compute_perplexity(model, ids, 2), expected, places=5)

    def test_mean_pooling_ignores_padding(self):
        hidden = torch.tensor([[[1., 3.], [3., 5.], [100., 100.]]])
        result = pool_hidden_states(hidden, torch.tensor([[1, 1, 0]]), "mean")
        self.assertTrue(torch.equal(result, torch.tensor([[2., 4.]])))

    def test_loader_never_drops_offline_option_on_typeerror(self):
        loader = Mock()
        loader.from_pretrained.side_effect = TypeError("unsupported option")
        with self.assertRaises(RuntimeError):
            _load_from_pretrained(loader, "model", True, "encoder")
        loader.from_pretrained.assert_called_once_with("model", local_files_only=True)

    def test_compute_alpha_respects_maximum(self) -> None:
        self.assertEqual(compute_alpha(0.9, 0.7, 0.5), 0.0)
        self.assertEqual(compute_alpha(-1.0, 0.7, 0.5), 0.5)

    def test_normalize_steering_vector_matches_receiver_scale(self) -> None:
        steering = torch.tensor([[3.0, 0.0, 0.0]])
        receiver = torch.tensor([[0.0, 4.0, 0.0]])
        normalized = normalize_steering_vector(steering, receiver)
        self.assertAlmostEqual(normalized.norm(dim=-1).item(), 4.0, places=5)

    def test_hook_only_modifies_last_token(self) -> None:
        hook = LayerSteeringHook()
        hook.set_state(torch.tensor([[1.0, 0.0, 0.0, 0.0]]), alpha=0.5)
        hidden = torch.zeros(1, 3, 4)
        hidden[:, -1, :] = 2.0

        output = hook(None, None, (hidden.clone(), "cache"))

        self.assertTrue(torch.equal(output[0][:, :-1, :], hidden[:, :-1, :]))
        self.assertFalse(torch.equal(output[0][:, -1, :], hidden[:, -1, :]))
        self.assertEqual(output[1], "cache")

    def test_hook_supports_list_outputs(self) -> None:
        hook = LayerSteeringHook()
        hook.set_state(torch.tensor([[1.0, 0.0, 0.0, 0.0]]), alpha=0.5)
        hidden = torch.zeros(1, 3, 4)
        hidden[:, -1, :] = 2.0

        output = hook(None, None, [hidden.clone(), "cache"])

        self.assertIsInstance(output, list)
        self.assertFalse(torch.equal(output[0][:, -1, :], hidden[:, -1, :]))
        self.assertEqual(output[1], "cache")

    def test_run_latent_steering_with_random_models(self) -> None:
        tokenizer = ToyTokenizer()
        generator = GPT2LMHeadModel(
            GPT2Config(
                len(tokenizer.token_to_id),
                n_positions=32,
                n_ctx=32,
                n_embd=16,
                n_layer=2,
                n_head=2,
                eos_token_id=tokenizer.eos_token_id,
            )
        )
        encoder = ToyEncoderModel(vocab_size=len(tokenizer.token_to_id), hidden_size=16)
        config = SteeringConfig(
            prompt="cybersecurity telemetry indicates",
            target_text="block suspicious login attempt",
            injection_layer=1,
            max_new_tokens=3,
            alpha_max=0.4,
            similarity_target=0.5,
            pooling="mean",
            device="cpu",
        )

        result = run_latent_steering(
            config=config,
            generator_model=generator,
            generator_tokenizer=tokenizer,
            encoder_model=encoder,
            encoder_tokenizer=tokenizer,
        )

        self.assertEqual(len(result.step_metrics), 3)
        self.assertGreater(result.perplexity, 0.0)
        self.assertTrue(result.generated_text)
        self.assertEqual(result.prompt, "cybersecurity telemetry indicates")
        self.assertEqual(result.target_text, "block suspicious login attempt")
        self.assertEqual(result.encoder_input_text, "block suspicious login attempt")
        self.assertEqual(result.injection_layer, 1)
        self.assertEqual(len(result.final_hidden_state_last_token), 16)
        self.assertTrue(result.final_top_tokens)
        self.assertTrue(all(0.0 <= metric.alpha <= 0.4 for metric in result.step_metrics))

    def test_static_alpha_mode_keeps_constant_alpha(self) -> None:
        tokenizer = ToyTokenizer()
        generator = GPT2LMHeadModel(
            GPT2Config(
                len(tokenizer.token_to_id),
                n_positions=32,
                n_ctx=32,
                n_embd=16,
                n_layer=2,
                n_head=2,
                eos_token_id=tokenizer.eos_token_id,
            )
        )
        encoder = ToyEncoderModel(vocab_size=len(tokenizer.token_to_id), hidden_size=16)
        config = SteeringConfig(
            prompt="cybersecurity telemetry indicates",
            target_text="block suspicious login attempt",
            injection_layer=1,
            max_new_tokens=2,
            alpha_max=0.3,
            alpha_mode="static",
            pooling="cls",
            device="cpu",
        )

        result = run_latent_steering(
            config=config,
            generator_model=generator,
            generator_tokenizer=tokenizer,
            encoder_model=encoder,
            encoder_tokenizer=tokenizer,
        )

        self.assertEqual([metric.alpha for metric in result.step_metrics], [0.3, 0.3])

    def test_tokenizer_loader_forces_slow_tokenizer(self) -> None:
        loader = Mock()
        expected = object()
        loader.from_pretrained.return_value = expected

        result = _load_from_pretrained(
            loader,
            "distilbert-base-uncased",
            local_files_only=True,
            kind="tokenizer",
            use_fast=False,
        )

        self.assertIs(result, expected)
        loader.from_pretrained.assert_called_once_with(
            "distilbert-base-uncased",
            use_fast=False,
            local_files_only=True,
        )

    def test_hidden_states_supports_legacy_tuple_outputs(self) -> None:
        hidden_states = (torch.randn(1, 3, 4), torch.randn(1, 3, 4))
        outputs = (torch.randn(1, 3, 5), ("cache",), hidden_states)

        resolved = _hidden_states(outputs)

        self.assertEqual(resolved, hidden_states)


if __name__ == "__main__":
    unittest.main()
