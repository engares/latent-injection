from dataclasses import asdict, dataclass
import math
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from .operators import OPERATORS, intervene

try:
    from transformers import AutoModel, AutoTokenizer
    try:
        from transformers import AutoModelForCausalLM
    except ImportError:
        from transformers import AutoModelWithLMHead as AutoModelForCausalLM
except ImportError:
    from pytorch_transformers import AutoModel, AutoTokenizer
    try:
        from pytorch_transformers import AutoModelForCausalLM
    except ImportError:
        from pytorch_transformers import AutoModelWithLMHead as AutoModelForCausalLM


@dataclass
class SteeringConfig:
    prompt: str
    target_text: str
    injection_layer: int = 4
    max_new_tokens: int = 16
    alpha_max: float = 0.5
    alpha_mode: str = "adaptive"
    similarity_target: float = 0.7
    update_interval: int = 1
    pooling: str = "cls"
    generator_model_name: str = "distilgpt2"
    encoder_model_name: str = "distilbert-base-uncased"
    device: Optional[str] = None
    local_files_only: bool = False
    steering_direction: str = "target"
    seed: int = 0
    target_examples: Optional[List[str]] = None
    contrast_examples: Optional[List[str]] = None
    injection_steps: Optional[int] = None
    intervention_operator: str = "legacy_add"


@dataclass
class StepMetric:
    step: int
    alpha: float
    similarity: float
    latent_cosine: float
    latency_ms: float
    similarity_updated: bool
    relative_perturbation: float
    norm_ratio: float


@dataclass
class SteeringResult:
    prompt: str
    target_text: str
    encoder_input_text: str
    encoder_input_texts: List[str]
    contrast_input_texts: List[str]
    injection_layer: int
    generated_text: str
    continuation_text: str
    final_similarity: Optional[float]
    perplexity: float
    step_metrics: List[StepMetric]
    final_hidden_state_last_token: List[float]
    final_top_tokens: List[Dict[str, Any]]

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["alpha_trajectory"] = [metric.alpha for metric in self.step_metrics]
        payload["similarity_trajectory"] = [metric.similarity for metric in self.step_metrics]
        payload["latent_cosine_trajectory"] = [metric.latent_cosine for metric in self.step_metrics]
        payload["latency_ms_trajectory"] = [metric.latency_ms for metric in self.step_metrics]
        return payload


def resolve_device(device: Optional[str] = None) -> str:
    if device:
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


def compute_alpha(similarity, similarity_target, alpha_max, gamma=0.5):
    if not math.isfinite(similarity_target) or not 0.0 < similarity_target <= 1.0:
        raise ValueError("similarity_target must be in (0, 1].")
    if not math.isfinite(alpha_max) or alpha_max < 0.0:
        raise ValueError("alpha_max must be finite and nonnegative.")
    if not math.isfinite(similarity) or not -1.000001 <= similarity <= 1.000001:
        raise ValueError("similarity must be a finite cosine similarity.")
    if not math.isfinite(gamma) or gamma <= 0.0:
        raise ValueError("gamma must be finite and positive.")
    if similarity >= similarity_target:
        return 0.0
    gap = (similarity_target - similarity) / similarity_target
    return alpha_max * min(1.0, gap ** gamma)


def normalize_steering_vector(
    steering_vector: torch.Tensor,
    receiver_hidden: torch.Tensor,
    eps: float = 1e-12,
) -> torch.Tensor:
    steering_norm = steering_vector.norm(dim=-1, keepdim=True).clamp_min(eps)
    receiver_scale = receiver_hidden.norm(dim=-1, keepdim=True).mean(dim=0, keepdim=True)
    return (steering_vector / steering_norm) * receiver_scale


def pool_hidden_states(
    hidden_states: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    pooling: str,
) -> torch.Tensor:
    if pooling == "cls":
        return hidden_states[:, 0, :]
    if pooling == "mean":
        if attention_mask is None:
            return hidden_states.mean(dim=1)
        weights = attention_mask.unsqueeze(-1).to(hidden_states.dtype)
        denom = weights.sum(dim=1).clamp_min(1.0)
        return (hidden_states * weights).sum(dim=1) / denom
    raise ValueError(f"Unsupported pooling strategy: {pooling}")


def encode_text(
    model: Any,
    tokenizer: Any,
    text: str,
    pooling: str,
    device: str,
) -> torch.Tensor:
    encoded = _encode_inputs(tokenizer, text, device)
    limit = getattr(model.config, "max_position_embeddings", None) if hasattr(model, "config") else None
    if limit is not None and encoded["input_ids"].shape[1] > limit:
        raise ValueError("Encoder input exceeds max_position_embeddings.")
    with torch.no_grad():
        outputs = model(**encoded)
    return pool_hidden_states(_last_hidden_state(outputs), encoded.get("attention_mask"), pooling)


def semantic_similarity(
    model: Any,
    tokenizer: Any,
    text: str,
    target_embedding: torch.Tensor,
    pooling: str,
    device: str,
) -> float:
    current_embedding = encode_text(model, tokenizer, text, pooling, device)
    similarity = F.cosine_similarity(current_embedding, target_embedding, dim=-1)
    return float(similarity.mean().item())


def load_pretrained_pair(config: SteeringConfig) -> Tuple[Any, Any, Any, Any]:
    generator_tokenizer = _load_tokenizer(config.generator_model_name, config.local_files_only)
    if generator_tokenizer.pad_token is None and generator_tokenizer.eos_token is not None:
        generator_tokenizer.pad_token = generator_tokenizer.eos_token

    generator_model = _load_causal_lm(config.generator_model_name, config.local_files_only)
    encoder_tokenizer = _load_tokenizer(config.encoder_model_name, config.local_files_only)
    encoder_model = _load_encoder(config.encoder_model_name, config.local_files_only)
    return generator_model, generator_tokenizer, encoder_model, encoder_tokenizer


class LayerSteeringHook:
    def __init__(self, operator="legacy_add") -> None:
        self.operator = operator
        self.alpha = 0.0
        self.steering_vector = None  # type: Optional[torch.Tensor]
        self.last_original = None  # type: Optional[torch.Tensor]
        self.last_modified = None  # type: Optional[torch.Tensor]

    def set_state(self, steering_vector: torch.Tensor, alpha: float) -> None:
        self.steering_vector = steering_vector
        self.alpha = alpha

    def __call__(self, _module: Any, _inputs: Any, output: Any) -> Any:
        hidden_states = output[0] if isinstance(output, (tuple, list)) else output
        original = hidden_states[:, -1, :].detach()
        self.last_original = original

        if self.steering_vector is None or self.alpha == 0.0:
            self.last_modified = original
            return output

        steered_hidden = hidden_states.clone()
        if self.operator == "legacy_add":
            offset = normalize_steering_vector(self.steering_vector, original)
            steered_hidden[:, -1, :] = steered_hidden[:, -1, :] + (self.alpha * offset)
        else:
            steered_hidden[:, -1, :] = intervene(original, self.steering_vector, self.alpha, self.operator)
        self.last_modified = steered_hidden[:, -1, :].detach()

        if isinstance(output, tuple):
            return (steered_hidden,) + output[1:]
        if isinstance(output, list):
            return [steered_hidden] + output[1:]
        return steered_hidden


def run_latent_steering(
    config: SteeringConfig,
    generator_model: Any,
    generator_tokenizer: Any,
    encoder_model: Any,
    encoder_tokenizer: Any,
) -> SteeringResult:
    if not config.prompt.strip():
        raise ValueError("Prompt must not be empty.")
    if not config.target_text.strip():
        raise ValueError("Target text must not be empty.")
    if config.max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be positive.")
    compute_alpha(0.0, config.similarity_target, config.alpha_max)
    if config.intervention_operator not in ("legacy_add",) + OPERATORS:
        raise ValueError("Unknown intervention_operator.")
    if config.intervention_operator != "legacy_add" and config.alpha_max > 1:
        raise ValueError("Matched perturbation strength must be <= 1.")
    if config.steering_direction not in {"target", "random", "contrastive"}:
        raise ValueError("steering_direction must be target, random or contrastive.")
    if config.injection_steps is not None and config.injection_steps <= 0:
        raise ValueError("injection_steps must be positive or None.")
    target_texts = [config.target_text] if config.target_examples is None else config.target_examples
    if not target_texts or any(not text.strip() for text in target_texts):
        raise ValueError("target_examples must contain nonempty texts.")
    if config.steering_direction == "contrastive":
        if not config.contrast_examples or any(not text.strip() for text in config.contrast_examples):
            raise ValueError("Contrastive steering requires nonempty contrast_examples.")
    if config.update_interval <= 0:
        raise ValueError("update_interval must be positive.")
    if config.alpha_mode not in {"adaptive", "static"}:
        raise ValueError("alpha_mode must be either 'adaptive' or 'static'.")

    device = resolve_device(config.device)
    generator_model = generator_model.to(device).eval()
    encoder_model = encoder_model.to(device).eval()

    target_embedding = torch.stack([
        encode_text(encoder_model, encoder_tokenizer, text, config.pooling, device)
        for text in target_texts
    ]).mean(dim=0)

    hidden_size = int(target_embedding.shape[-1])
    layer = _resolve_injection_layer(generator_model, config.injection_layer)
    receiver_hidden_size = int(getattr(generator_model.config, "n_embd", hidden_size))
    if hidden_size != receiver_hidden_size:
        raise ValueError(
            "Encoder and generator hidden sizes must match for training-free injection. "
            f"Got encoder={hidden_size} and generator={receiver_hidden_size}."
        )

    input_ids = _encode_inputs(generator_tokenizer, config.prompt, device)["input_ids"]

    prompt_length = input_ids.shape[1]
    context_limit = getattr(generator_model.config, "n_positions", None)
    if context_limit is not None and prompt_length + config.max_new_tokens > context_limit:
        raise ValueError("Prompt plus max_new_tokens exceeds the generator context window.")
    steering_vector = target_embedding
    if config.steering_direction == "contrastive":
        neutral_embedding = torch.stack([
            encode_text(encoder_model, encoder_tokenizer, text, config.pooling, device)
            for text in config.contrast_examples
        ]).mean(dim=0)
        steering_vector = target_embedding - neutral_embedding
        if steering_vector.norm().item() <= 1e-12:
            raise ValueError("Contrastive direction has zero norm; use distinct example groups.")
    if config.steering_direction == "random":
        random_generator = torch.Generator().manual_seed(config.seed)
        steering_vector = torch.randn(target_embedding.shape, generator=random_generator).to(
            device=device, dtype=target_embedding.dtype,
        )

    hook = LayerSteeringHook(config.intervention_operator)
    step_metrics = []  # type: List[StepMetric]
    last_outputs = None
    similarity = 0.0
    alpha = config.alpha_max
    handle = layer.register_forward_hook(hook)
    try:
        with torch.no_grad():
            for step in range(config.max_new_tokens):
                _synchronize(device)
                start_time = time.perf_counter()
                similarity_updated = step % config.update_interval == 0
                if similarity_updated:
                    partial_text = generator_tokenizer.decode(
                        input_ids[0, prompt_length:].tolist() if step else input_ids[0].tolist(),
                        skip_special_tokens=True,
                    )
                    similarity = semantic_similarity(
                        encoder_model,
                        encoder_tokenizer,
                        partial_text,
                        target_embedding,
                        config.pooling,
                        device,
                    )
                    if config.alpha_mode == "adaptive":
                        alpha = compute_alpha(similarity, config.similarity_target, config.alpha_max)

                if config.injection_steps is not None and step >= config.injection_steps:
                    alpha = 0.0
                hook.set_state(steering_vector, alpha)
                outputs = _forward_with_hidden_states(generator_model, input_ids)
                last_outputs = outputs
                next_token = _logits(outputs)[:, -1, :].argmax(dim=-1, keepdim=True)
                input_ids = torch.cat([input_ids, next_token], dim=-1)

                latent_cosine = _latent_cosine(hook)
                _synchronize(device)
                latency_ms = (time.perf_counter() - start_time) * 1000.0
                step_metrics.append(
                    StepMetric(
                        step=step,
                        alpha=alpha,
                        similarity=similarity,
                        latent_cosine=latent_cosine,
                        latency_ms=latency_ms,
                        similarity_updated=similarity_updated,
                        relative_perturbation=float(((hook.last_modified - hook.last_original).norm(dim=-1)
                                                     / hook.last_original.norm(dim=-1).clamp_min(1e-12)).mean().item()) if hook.last_original is not None else 0.0,
                        norm_ratio=float((hook.last_modified.norm(dim=-1)
                                          / hook.last_original.norm(dim=-1).clamp_min(1e-12)).mean().item()) if hook.last_original is not None else 1.0,
                    )
                )
                if next_token.item() == getattr(generator_tokenizer, "eos_token_id", None):
                    break
    finally:
        handle.remove()

    generated_text = generator_tokenizer.decode(input_ids[0].tolist(), skip_special_tokens=True)
    continuation_text = generator_tokenizer.decode(input_ids[0, prompt_length:].tolist(), skip_special_tokens=True)
    final_similarity = semantic_similarity(
        encoder_model, encoder_tokenizer, continuation_text, target_embedding, config.pooling, device,
    ) if continuation_text.strip() else None
    perplexity = _compute_perplexity(generator_model, input_ids, prompt_length)
    final_hidden_state = _hidden_states(last_outputs)[-1][:, -1, :].detach().cpu().tolist()[0]
    final_top_tokens = _top_token_predictions(
        _logits(last_outputs)[:, -1, :],
        generator_tokenizer,
    )
    return SteeringResult(
        prompt=config.prompt,
        target_text=config.target_text,
        encoder_input_text=target_texts[0],
        encoder_input_texts=list(target_texts),
        contrast_input_texts=list(config.contrast_examples) if config.steering_direction == "contrastive" else [],
        injection_layer=config.injection_layer,
        generated_text=generated_text,
        continuation_text=continuation_text,
        final_similarity=final_similarity,
        perplexity=perplexity,
        step_metrics=step_metrics,
        final_hidden_state_last_token=final_hidden_state,
        final_top_tokens=final_top_tokens,
    )


def _synchronize(device: str) -> None:
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def _compute_perplexity(model: Any, input_ids: torch.Tensor, prompt_length: int) -> float:
    # Score only continuation tokens, conditioned on the prompt, with no hook.
    with torch.no_grad():
        logits = _logits(model(input_ids=input_ids))
        loss = F.cross_entropy(
            logits[:, prompt_length - 1:-1, :].reshape(-1, logits.shape[-1]),
            input_ids[:, prompt_length:].reshape(-1),
        )
    return float(math.exp(loss.item()))


def _latent_cosine(hook: LayerSteeringHook) -> float:
    if hook.last_original is None or hook.last_modified is None:
        return 1.0
    cosine = F.cosine_similarity(hook.last_original, hook.last_modified, dim=-1)
    return float(cosine.mean().item())


def _resolve_injection_layer(model: Any, injection_layer: int) -> Any:
    blocks = getattr(getattr(model, "transformer", None), "h", None)
    if blocks is None:
        raise TypeError("Generator model does not expose GPT-style transformer blocks at model.transformer.h.")
    if injection_layer < 0 or injection_layer >= len(blocks):
        raise ValueError(f"injection_layer must be in [0, {len(blocks) - 1}], got {injection_layer}.")
    return blocks[injection_layer]


def _load_tokenizer(model_name: str, local_files_only: bool) -> Any:
    # Slow tokenizers avoid the Rust `tokenizers` dependency on older Jetson setups.
    return _load_from_pretrained(
        AutoTokenizer,
        model_name,
        local_files_only,
        kind="tokenizer",
        use_fast=False,
    )


def _load_causal_lm(model_name: str, local_files_only: bool) -> Any:
    return _load_from_pretrained(
        AutoModelForCausalLM,
        model_name,
        local_files_only,
        kind="causal LM",
    )


def _load_encoder(model_name: str, local_files_only: bool) -> Any:
    return _load_from_pretrained(
        AutoModel,
        model_name,
        local_files_only,
        kind="encoder",
    )


def _load_from_pretrained(
    loader: Any,
    model_name: str,
    local_files_only: bool,
    kind: str,
    **extra_kwargs: Any,
) -> Any:
    kwargs = dict(extra_kwargs)
    if local_files_only:
        kwargs["local_files_only"] = True
    try:
        return loader.from_pretrained(model_name, **kwargs)
    except Exception as exc:
        mode = "local cache only" if local_files_only else "remote download or local cache"
        raise RuntimeError(
            f"Could not load {kind} '{model_name}' using {mode}. "
            "If you are offline, pre-download the model and rerun with --local-files-only."
        ) from exc


def _encode_inputs(tokenizer: Any, text: str, device: str) -> Dict[str, torch.Tensor]:
    input_ids = tokenizer.encode(text, return_tensors="pt")
    if not isinstance(input_ids, torch.Tensor):
        input_ids = torch.tensor([input_ids], dtype=torch.long)
    input_ids = input_ids.to(device)
    return {
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids),
    }


def _last_hidden_state(outputs: Any) -> torch.Tensor:
    if hasattr(outputs, "last_hidden_state"):
        return outputs.last_hidden_state
    return outputs[0]


def _logits(outputs: Any) -> torch.Tensor:
    if hasattr(outputs, "logits"):
        return outputs.logits
    return outputs[0]


def _hidden_states(outputs: Any) -> Tuple[torch.Tensor, ...]:
    if hasattr(outputs, "hidden_states") and outputs.hidden_states is not None:
        return outputs.hidden_states
    if isinstance(outputs, (tuple, list)):
        for item in reversed(outputs[1:]):
            if isinstance(item, (tuple, list)) and item and all(isinstance(tensor, torch.Tensor) for tensor in item):
                return tuple(item)
    raise TypeError("Model outputs do not expose hidden_states. Run the forward pass with output_hidden_states=True.")


def _top_token_predictions(logits: torch.Tensor, tokenizer: Any, k: int = 5) -> List[Dict[str, Any]]:
    probs = F.softmax(logits, dim=-1)
    top_probs, top_ids = torch.topk(probs, k=min(k, probs.shape[-1]), dim=-1)
    result = []
    for prob, token_id in zip(top_probs[0], top_ids[0]):
        decoded = tokenizer.decode([int(token_id)], skip_special_tokens=False)
        result.append(
            {
                "token_id": int(token_id),
                "token_text": decoded,
                "probability": float(prob.item()),
            }
        )
    return result



def _forward_with_hidden_states(model: Any, input_ids: torch.Tensor) -> Any:
    try:
        return model(input_ids=input_ids, output_hidden_states=True)
    except TypeError:
        previous = getattr(model.config, "output_hidden_states", False)
        model.config.output_hidden_states = True
        try:
            return model(input_ids=input_ids)
        finally:
            model.config.output_hidden_states = previous
