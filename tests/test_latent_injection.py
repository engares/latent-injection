from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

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
from latent_injection.core import _hidden_states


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
