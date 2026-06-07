from dataclasses import asdict, dataclass
import math
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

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


@dataclass
class StepMetric:
    step: int
    alpha: float
    similarity: float
    latent_cosine: float
    latency_ms: float


@dataclass
class SteeringResult:
    prompt: str
    target_text: str
    encoder_input_text: str
    injection_layer: int
    generated_text: str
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


def compute_alpha(similarity: float, similarity_target: float, alpha_max: float) -> float:
    gap = max(0.0, similarity_target - similarity)
    return min(alpha_max, alpha_max * gap)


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
    def __init__(self) -> None:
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

        offset = normalize_steering_vector(self.steering_vector, original)
        steered_hidden = hidden_states.clone()
        steered_hidden[:, -1, :] = steered_hidden[:, -1, :] + (self.alpha * offset)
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
    if config.update_interval <= 0:
        raise ValueError("update_interval must be positive.")
    if config.alpha_mode not in {"adaptive", "static"}:
        raise ValueError("alpha_mode must be either 'adaptive' or 'static'.")

    device = resolve_device(config.device)
    generator_model = generator_model.to(device).eval()
    encoder_model = encoder_model.to(device).eval()

    target_embedding = encode_text(
        encoder_model,
        encoder_tokenizer,
        config.target_text,
        config.pooling,
        device,
    )

    hidden_size = int(target_embedding.shape[-1])
    layer = _resolve_injection_layer(generator_model, config.injection_layer)
    receiver_hidden_size = int(getattr(generator_model.config, "n_embd", hidden_size))
    if hidden_size != receiver_hidden_size:
        raise ValueError(
            "Encoder and generator hidden sizes must match for training-free injection. "
            f"Got encoder={hidden_size} and generator={receiver_hidden_size}."
        )

    input_ids = _encode_inputs(generator_tokenizer, config.prompt, device)["input_ids"]

    hook = LayerSteeringHook()
    handle = layer.register_forward_hook(hook)
    step_metrics = []  # type: List[StepMetric]
    last_outputs = None
    similarity = semantic_similarity(
        encoder_model,
        encoder_tokenizer,
        config.prompt,
        target_embedding,
        config.pooling,
        device,
    )
    alpha = config.alpha_max if config.alpha_mode == "static" else compute_alpha(
        similarity,
        config.similarity_target,
        config.alpha_max,
    )

    try:
        with torch.no_grad():
            for step in range(config.max_new_tokens):
                if step % config.update_interval == 0:
                    partial_text = generator_tokenizer.decode(
                        input_ids[0].tolist(),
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

                hook.set_state(target_embedding, alpha)
                start_time = time.perf_counter()
                outputs = _forward_with_hidden_states(generator_model, input_ids)
                last_outputs = outputs
                latency_ms = (time.perf_counter() - start_time) * 1000.0
                next_token = _logits(outputs)[:, -1, :].argmax(dim=-1, keepdim=True)
                input_ids = torch.cat([input_ids, next_token], dim=-1)

                latent_cosine = _latent_cosine(hook)
                step_metrics.append(
                    StepMetric(
                        step=step,
                        alpha=alpha,
                        similarity=similarity,
                        latent_cosine=latent_cosine,
                        latency_ms=latency_ms,
                    )
                )
    finally:
        handle.remove()

    generated_text = generator_tokenizer.decode(input_ids[0].tolist(), skip_special_tokens=True)
    perplexity = _compute_perplexity(generator_model, input_ids)
    final_hidden_state = _hidden_states(last_outputs)[-1][:, -1, :].detach().cpu().tolist()[0]
    final_top_tokens = _top_token_predictions(
        _logits(last_outputs)[:, -1, :],
        generator_tokenizer,
    )
    return SteeringResult(
        prompt=config.prompt,
        target_text=config.target_text,
        encoder_input_text=config.target_text,
        injection_layer=config.injection_layer,
        generated_text=generated_text,
        perplexity=perplexity,
        step_metrics=step_metrics,
        final_hidden_state_last_token=final_hidden_state,
        final_top_tokens=final_top_tokens,
    )


def _compute_perplexity(model: Any, input_ids: torch.Tensor) -> float:
    with torch.no_grad():
        outputs = _forward_with_labels(model, input_ids)
        loss = _loss(outputs)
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
    except TypeError:
        try:
            return loader.from_pretrained(model_name)
        except Exception as exc:
            mode = "local cache only" if local_files_only else "remote download or local cache"
            raise RuntimeError(
                f"Could not load {kind} '{model_name}' using {mode}. "
                "If you are offline, pre-download the model and rerun with --local-files-only."
            ) from exc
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


def _loss(outputs: Any) -> torch.Tensor:
    if hasattr(outputs, "loss"):
        return outputs.loss
    return outputs[0]


def _forward_with_labels(model: Any, input_ids: torch.Tensor) -> Any:
    try:
        return model(input_ids=input_ids, labels=input_ids)
    except TypeError:
        return model(input_ids=input_ids, lm_labels=input_ids)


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
