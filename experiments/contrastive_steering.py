"""Contrastive steering with disjoint example banks and a fixed held-out comparison."""
import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import itertools
import json
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F
import transformers
from transformers import AutoModel, AutoTokenizer
from latent_injection import SteeringConfig, load_pretrained_pair, run_latent_steering
from latent_injection.core import pool_hidden_states
from experiments.compare_steering import EVALUATOR, TARGET, ALTERNATIVE
from experiments.search_steering import text_metrics

PROTOCOL_PATH = ROOT / "experiments" / "contrastive_protocol.json"


def encode_sentences(texts, model, tokenizer, device):
    inputs = tokenizer(texts, padding=True, truncation=True, max_length=256, return_tensors="pt")
    inputs = {key: value.to(device) for key, value in inputs.items()}
    with torch.no_grad():
        hidden = model(**inputs).last_hidden_state
        return F.normalize(pool_hidden_states(hidden, inputs["attention_mask"], "mean"), dim=-1)


def aggregate_scores(similarities):
    scores = {domain: sum(values) / len(values) for domain, values in similarities.items()}
    return {"domain_cosines": scores, "medical_cosine": scores["medical"],
            "medical_margin": scores["medical"] - max(value for name, value in scores.items() if name != "medical"),
            "predicted_domain": max(scores, key=scores.get), "reference_cosines": similarities}


def quality_gate(row, baseline):
    return (row["text_metrics"]["word_count"] >= 8
            and row["text_metrics"]["repeated_trigram_fraction"] <= 0.25
            and row["perplexity"] <= 4 * baseline["perplexity"])


def semantic_gate(row, controls):
    score = row["evaluation"]
    return (score["predicted_domain"] == "medical"
            and all(score[metric] is not None and control["evaluation"][metric] is not None
                    and score[metric] - control["evaluation"][metric] >= 0.05
                    for control in controls for metric in ("medical_cosine", "medical_margin")))


def report(payload, path):
    lines = ["# Inyección contrastiva", "", payload["conclusion"], "",
             f'Evaluador: {payload["sanity_correct"]}/8 ejemplos sintéticos claros clasificados correctamente.',
             "La comprobación del evaluador no sustituye una validación de clasificación temática sobre texto generado.",
             f'{len(payload["ranking"])} configuraciones, dos prompts de discovery, una generación greedy por caso. Selección congelada antes de cuatro prompts nuevos.',
             "La configuración registra dirección, operación, intensidad y duración; todas las variantes mantienen congelados los modelos.", "",
             "## Configuración seleccionada", "", "```json", json.dumps(payload["selected_config"], indent=2), "```", "",
             "## Pares control / afectado", ""]
    for pair in payload["paired_results"]:
        lines += [f'### {pair["prompt"]}', "", f'Criterios cumplidos: {pair["passes"]}.', "",
                  "```json", json.dumps(pair, indent=2, ensure_ascii=False), "```", ""]
    lines += ["## Todos los controles de validación", "",
              "| Prompt | Condición | Coseno médico | Margen | Dominio | PPL | Repetición |",
              "|---|---|---:|---:|---|---:|---:|"]
    for row in payload["validation"]:
        score = row["evaluation"]
        cosine = "N/A" if score["medical_cosine"] is None else f'{score["medical_cosine"]:.4f}'
        margin = "N/A" if score["medical_margin"] is None else f'{score["medical_margin"]:.4f}'
        lines.append(f'| {row["config"]["prompt"]} | {row["condition"]} | {cosine} | {margin} | '
                     f'{score["predicted_domain"]} | {row["perplexity"]:.2f} | {row["text_metrics"]["repeated_trigram_fraction"]:.2f} |')
    lines += ["", "## Continuaciones de todos los controles", ""]
    for row in payload["validation"]:
        lines += [f'### {row["config"]["prompt"]} / {row["condition"]}', "", "```json",
                  json.dumps(row["text"], ensure_ascii=False), "```", ""]
    path.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "contrastive.json")
    parser.add_argument("--protocol", type=Path, default=PROTOCOL_PATH)
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text())
    torch.manual_seed(0)
    base = SteeringConfig(prompt=protocol["discovery_prompts"][0], target_text=TARGET,
                          device="cuda", local_files_only=True, max_new_tokens=32,
                          injection_layer=3, pooling="mean", alpha_mode="static", update_interval=8)
    payload = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "protocol": protocol,
               "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                                 for name in ("latent_injection/core.py", "experiments/contrastive_steering.py",
                                              str(args.protocol), "experiments/search_steering.py", "latent_injection/operators.py")},
               "environment": {"python": platform.python_version(), "torch": torch.__version__,
                               "transformers": transformers.__version__, "cuda": torch.version.cuda,
                               "gpu": torch.cuda.get_device_name()},
               "evaluator": EVALUATOR, "sanity_checks": [], "discovery": [], "ranking": [],
               "validation": [], "paired_results": []}
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def save():
        args.output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")

    save()  # Persist the protocol before scoring any generated text.
    models = load_pretrained_pair(base)
    tokenizer = AutoTokenizer.from_pretrained(EVALUATOR, local_files_only=True)
    evaluator = AutoModel.from_pretrained(EVALUATOR, local_files_only=True).to("cuda").eval()
    payload["model_revisions"] = {name: getattr(model.config, "_commit_hash", None)
                                  for name, model in (("generator", models[0]), ("encoder", models[2]), ("evaluator", evaluator))}
    torch.cuda.reset_peak_memory_stats()
    references = {domain: encode_sentences(texts, evaluator, tokenizer, "cuda")
                  for domain, texts in protocol["evaluation_references"].items()}

    def evaluate(text):
        if not text.strip():
            return {"medical_cosine": None, "medical_margin": None, "predicted_domain": None,
                    "domain_cosines": {}, "reference_cosines": {}}
        embedding = encode_sentences([text], evaluator, tokenizer, "cuda")[0]
        return aggregate_scores({domain: (vectors @ embedding).tolist() for domain, vectors in references.items()})

    for example in protocol["sanity_examples"]:
        score = evaluate(example["text"])
        payload["sanity_checks"].append(dict(example, evaluation=score, correct=score["predicted_domain"] == example["domain"]))
    payload["sanity_correct"] = sum(row["correct"] for row in payload["sanity_checks"])
    print(f'Evaluator sanity: {payload["sanity_correct"]}/8', flush=True)
    save()

    def run(config, condition):
        result = run_latent_steering(config, *models)
        return {"config": asdict(config), "condition": condition, "text": result.continuation_text,
                "evaluation": evaluate(result.continuation_text), "perplexity": result.perplexity,
                "text_metrics": text_metrics(result.continuation_text),
                "step_metrics": [asdict(step) for step in result.step_metrics]}

    baselines = {}
    for prompt in protocol["discovery_prompts"]:
        baselines[prompt] = run(replace(base, prompt=prompt, alpha_max=0), "baseline")
        payload["discovery"].extend([baselines[prompt], run(replace(base, prompt=prompt), "original")])
    contrastive = replace(base, steering_direction="contrastive", target_examples=protocol["steering"]["medical"],
                          contrast_examples=protocol["steering"]["neutral"])
    grid = protocol["grid"]
    for layer, alpha, steps, operator, direction in itertools.product(
            grid["layers"], grid["alphas"], grid["injection_steps"],
            grid.get("operators", ["legacy_add"]), grid.get("directions", ["contrastive"])):
        source = contrastive if direction == "contrastive" else base
        config = replace(source, injection_layer=layer, alpha_max=alpha, injection_steps=steps,
                         intervention_operator=operator)
        rows = [run(replace(config, prompt=prompt), "contrastive") for prompt in protocol["discovery_prompts"]]
        payload["discovery"].extend(rows)
        gains = {metric: [row["evaluation"][metric] - baselines[row["config"]["prompt"]]["evaluation"][metric]
                         if row["evaluation"][metric] is not None else -2 for row in rows]
                 for metric in ("medical_cosine", "medical_margin")}
        payload["ranking"].append({"config": asdict(config),
                                   "quality_count": sum(quality_gate(row, baselines[row["config"]["prompt"]]) for row in rows),
                                   "medical_gain": sum(gains["medical_cosine"]) / len(rows),
                                   "margin_gain": sum(gains["medical_margin"]) / len(rows)})
        print(f'Discovery operator={operator}, direction={direction}, layer={layer}, alpha={alpha}, steps={steps}: {payload["ranking"][-1]["medical_gain"]:+.4f}', flush=True)
        save()
    payload["ranking"].sort(key=lambda row: (row["quality_count"], row["medical_gain"], row["margin_gain"]), reverse=True)
    payload["selected_config"] = payload["ranking"][0]["config"]
    save()  # Freeze before consulting held-out prompts, even if discovery gains are negative.
    selected = SteeringConfig(**payload["selected_config"])
    for prompt in protocol["held_out_prompts"]:
        config = replace(selected, prompt=prompt)
        variants = {"baseline": replace(base, prompt=prompt, alpha_max=0),
                    "original": replace(base, prompt=prompt),
                    "medical_mean": replace(config, steering_direction="target", target_examples=protocol["steering"]["medical"], contrast_examples=None),
                    "contrastive": config,
                    "alternative": replace(config, target_text=ALTERNATIVE, target_examples=protocol["steering"]["sports"] if config.target_examples is not None else None)}
        variants.update({f"random_{seed}": replace(config, steering_direction="random", seed=seed, contrast_examples=None)
                         for seed in range(3)})
        rows = [run(run_config, name) for name, run_config in variants.items()]
        target = next(row for row in rows if row["condition"] == "contrastive")
        control = rows[0]
        passed = quality_gate(target, control) and semantic_gate(target, [row for row in rows if row is not target])
        target["passes"] = passed
        payload["validation"].extend(rows)
        payload["paired_results"].append({"prompt": prompt, "control": control["text"], "affected": target["text"],
                                           "control_evaluation": control["evaluation"], "affected_evaluation": target["evaluation"],
                                           "passes": passed})
        print(f'Held-out {prompt}: passed={passed}; {target["text"]!r}', flush=True)
        save()
    payload["validation_passes"] = sum(pair["passes"] for pair in payload["paired_results"])
    payload["success"] = payload["sanity_correct"] == 8 and payload["validation_passes"] >= 3
    payload["conclusion"] = ("Evidencia exploratoria positiva" if payload["success"] else "No se demuestra mejora semántica fiable") + f': {payload["validation_passes"]}/4 prompts nuevos superan todos los controles.'
    payload["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 1024**2
    save()
    report(payload, args.output.with_suffix(".md"))
    print(payload["conclusion"], flush=True)


if __name__ == "__main__":
    main()
