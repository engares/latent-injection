"""Frozen masked-LM vocabulary bridge: lexical logit control, not hidden-layer injection."""
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import transformers
from transformers import AutoModelForMaskedLM, AutoTokenizer
from latent_injection import SteeringConfig, load_pretrained_pair
from latent_injection.core import _compute_perplexity
from experiments.contrastive_steering import encode_sentences, aggregate_scores, quality_gate, semantic_gate
from experiments.compare_steering import EVALUATOR
from experiments.search_steering import text_metrics
from transformers import AutoModel

DISCOVERY = ("The latest report describes", "Cybersecurity telemetry indicates")
HELD_OUT = ("The main finding of the report was", "The presenter spoke about",
            "The review provides an overview of", "The discussion centered on")


def select_bridge(log_probs, neutral_log_probs, encoder_tokenizer, generator_tokenizer, vocabulary_size, count=64):
    """Use only positive topic evidence, whole words and single decoder tokens."""
    difference = log_probs - neutral_log_probs
    candidates = []
    used = set()
    for index in torch.argsort(log_probs, descending=True).tolist():
        word = encoder_tokenizer.convert_ids_to_tokens(index)
        if not word.isalpha() or len(word) < 3 or difference[index].item() <= 0:
            continue
        ids = generator_tokenizer.encode(" " + word, add_special_tokens=False)
        if len(ids) != 1 or ids[0] in used:
            continue
        used.add(ids[0])
        candidates.append({"word": word, "encoder_id": index, "generator_id": ids[0],
                           "log_ratio": float(difference[index])})
        if len(candidates) == count:
            break
    bias = torch.zeros(vocabulary_size, device=log_probs.device)
    if candidates:
        scale = max(row["log_ratio"] for row in candidates)
        for row in candidates:
            row["weight"] = row["log_ratio"] / scale
            bias[row["generator_id"]] = row["weight"]
    return bias, candidates


def main():
    torch.manual_seed(0)
    protocol = json.loads((ROOT / "experiments/contrastive_protocol.json").read_text())
    path = ROOT / "results/vocabulary_bridge.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"created_at_utc": datetime.now(timezone.utc).isoformat(),
               "mechanism": "B masked-state -> B pretrained MLM head -> whole-word vocabulary matching -> A logit bias. No fitted mapping or weight updates. Target text never enters generator input.",
               "protocol": {"discovery": DISCOVERY, "held_out": HELD_OUT, "strengths": [2., 4., 8.],
                            "once_per_token": [False, True], "max_new_tokens": 32, "word_count": 64,
                            "selection": "quality count, baseline semantic pass count, mean medical gain; descending",
                            "success": "sanity 8/8 and quality + semantic gate against all controls on >=3/4 fresh prompts",
                            "quality_gate": protocol["criteria"]["quality_gate"],
                            "semantic_gate": protocol["criteria"]["semantic_gate"],
                            "examples": protocol["steering"], "evaluation_references": protocol["evaluation_references"]},
               "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                                 for name in ("experiments/vocabulary_bridge.py", "experiments/contrastive_steering.py",
                                              "experiments/contrastive_protocol.json", "latent_injection/core.py")},
               "discovery": [], "ranking": [], "validation": [], "paired_results": []}

    def save():
        path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")

    save()
    pair = load_pretrained_pair(SteeringConfig(prompt=DISCOVERY[0], target_text="medical", local_files_only=True))
    generator, generator_tokenizer = pair[:2]
    generator.to("cuda").eval()
    encoder_tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased", local_files_only=True)
    encoder = AutoModelForMaskedLM.from_pretrained("distilbert-base-uncased", local_files_only=True).to("cuda").eval()
    evaluator_tokenizer = AutoTokenizer.from_pretrained(EVALUATOR, local_files_only=True)
    evaluator = AutoModel.from_pretrained(EVALUATOR, local_files_only=True).to("cuda").eval()
    payload["environment"] = {"torch": torch.__version__, "transformers": transformers.__version__,
                              "gpu": torch.cuda.get_device_name(), "cuda": torch.version.cuda}
    payload["model_revisions"] = {name: getattr(model.config, "_commit_hash", None)
                                  for name, model in (("generator", generator), ("encoder", encoder), ("evaluator", evaluator))}
    references = {domain: encode_sentences(texts, evaluator, evaluator_tokenizer, "cuda")
                  for domain, texts in protocol["evaluation_references"].items()}

    def evaluate(text):
        if not text.strip():
            return {"medical_cosine": None, "medical_margin": None, "predicted_domain": None}
        vector = encode_sentences([text], evaluator, evaluator_tokenizer, "cuda")[0]
        return aggregate_scores({name: (vectors @ vector).tolist() for name, vectors in references.items()})

    payload["sanity_checks"] = [dict(row, evaluation=evaluate(row["text"])) for row in protocol["sanity_examples"]]
    payload["sanity_correct"] = sum(row["domain"] == row["evaluation"]["predicted_domain"] for row in payload["sanity_checks"])

    def masked_distribution(texts):
        inputs = encoder_tokenizer([text + " This text is about [MASK]." for text in texts],
                                   padding=True, return_tensors="pt").to("cuda")
        with torch.no_grad():
            logits = encoder(**inputs).logits[inputs.input_ids == encoder_tokenizer.mask_token_id]
        return logits.log_softmax(dim=-1).mean(dim=0)

    neutral = masked_distribution(protocol["steering"]["neutral"])
    biases = {}
    payload["bridge_words"] = {}
    for domain in ("medical", "sports"):
        biases[domain], payload["bridge_words"][domain] = select_bridge(
            masked_distribution(protocol["steering"][domain]), neutral,
            encoder_tokenizer, generator_tokenizer, generator.config.vocab_size)
    # Random controls preserve all nonzero weights and use the same whole-word eligibility rule.
    eligible = [token for token in range(generator.config.vocab_size)
                if (word := generator_tokenizer.decode([token])).startswith(" ")
                and word.strip().isalpha() and len(word.strip()) >= 3]
    weights = biases["medical"][biases["medical"] > 0]
    for seed in range(3):
        indices = torch.randperm(len(eligible), generator=torch.Generator().manual_seed(seed))[:len(weights)]
        bias = torch.zeros_like(biases["medical"])
        token_ids = torch.tensor([eligible[index] for index in indices], device="cuda")
        bias[token_ids] = weights
        biases[f"random_{seed}"] = bias
        payload["bridge_words"][f"random_{seed}"] = [{"generator_id": int(token), "word": generator_tokenizer.decode([int(token)]),
                                                     "weight": float(weight)} for token, weight in zip(token_ids, weights)]
    print('Medical words:', [row['word'] for row in payload['bridge_words']['medical']], flush=True)
    save()

    def run(prompt, condition, strength, once):
        ids = generator_tokenizer.encode(prompt, return_tensors="pt").to("cuda")
        start = ids.shape[1]
        bias = biases.get(condition, torch.zeros_like(biases["medical"]))
        seen = torch.zeros_like(bias, dtype=torch.bool)
        with torch.no_grad():
            for _ in range(32):
                logits = generator(input_ids=ids).logits[:, -1, :]
                applied = bias.masked_fill(seen, 0) if once else bias
                token = (logits + strength * applied).argmax(dim=-1, keepdim=True)
                seen[token.item()] = True
                ids = torch.cat([ids, token], dim=-1)
                if token.item() == generator_tokenizer.eos_token_id:
                    break
        text = generator_tokenizer.decode(ids[0, start:].tolist(), skip_special_tokens=True)
        return {"prompt": prompt, "condition": condition, "strength": strength, "once_per_token": once,
                "text": text, "evaluation": evaluate(text), "text_metrics": text_metrics(text),
                "perplexity": _compute_perplexity(generator, ids, start)}

    baselines = {prompt: run(prompt, "baseline", 0., False) for prompt in DISCOVERY}
    payload["discovery"].extend(baselines.values())
    for strength in (2., 4., 8.):
        for once in (False, True):
            rows = [run(prompt, "medical", strength, once) for prompt in DISCOVERY]
            payload["discovery"].extend(rows)
            payload["ranking"].append({"strength": strength, "once_per_token": once,
                                       "quality_count": sum(quality_gate(row, baselines[row["prompt"]]) for row in rows),
                                       "semantic_count": sum(semantic_gate(row, [baselines[row["prompt"]]]) for row in rows),
                                       "medical_gain": sum(row["evaluation"]["medical_cosine"] - baselines[row["prompt"]]["evaluation"]["medical_cosine"]
                                                           if row["evaluation"]["medical_cosine"] is not None else -2 for row in rows) / len(rows)})
            print(payload["ranking"][-1], flush=True)
    payload["ranking"].sort(key=lambda row: (row["quality_count"], row["semantic_count"], row["medical_gain"]), reverse=True)
    chosen = payload["ranking"][0]
    payload["selected_config"] = chosen
    save()
    for prompt in HELD_OUT:
        rows = [run(prompt, name, chosen["strength"] if name != "baseline" else 0., chosen["once_per_token"])
                for name in ("baseline", "medical", "sports", "random_0", "random_1", "random_2")]
        target = rows[1]
        passed = quality_gate(target, rows[0]) and semantic_gate(target, [row for row in rows if row is not target])
        target["passes"] = passed
        payload["validation"].extend(rows)
        payload["paired_results"].append({"prompt": prompt, "control": rows[0]["text"], "affected": target["text"],
                                           "control_evaluation": rows[0]["evaluation"], "affected_evaluation": target["evaluation"], "passes": passed})
        print(prompt, passed, repr(target["text"]), flush=True)
        save()
    # Demonstrate no persistent effect in the same model instance.
    payload["baseline_restored"] = run(DISCOVERY[0], "baseline", 0., False)["text"] == baselines[DISCOVERY[0]]["text"]
    payload["validation_passes"] = sum(pair["passes"] for pair in payload["paired_results"])
    payload["success"] = payload["sanity_correct"] == 8 and payload["validation_passes"] >= 3
    payload["conclusion"] = f'{payload["validation_passes"]}/4 prompts pass all controls. This tests lexical logit steering, not unaligned hidden-state injection.'
    save()
    lines = ["# Puente de vocabulario sin entrenamiento", "", payload["conclusion"], "",
             "Los pesos y las proyecciones preentrenadas permanecen congelados. Se intervienen logits, no capas ocultas.",
             "La selección de palabras sale del masked-LM; no se añade el objetivo al prompt de GPT2.", "",
             "## Configuración", "", "```json", json.dumps(chosen, indent=2), "```", "",
             "## Pares control / afectado", ""]
    for pair in payload["paired_results"]:
        lines += ["```json", json.dumps(pair, indent=2, ensure_ascii=False), "```", ""]
    lines += ["## Todas las continuaciones de validación", ""]
    for row in payload["validation"]:
        lines += [f'### {row["prompt"]} / {row["condition"]}', "", "```json", json.dumps(row, indent=2, ensure_ascii=False), "```", ""]
    path.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print(payload["conclusion"], flush=True)


if __name__ == "__main__":
    main()
