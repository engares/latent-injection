"""Post-hoc confirmation of the health-related example found in discovery row 117."""
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from transformers import AutoModel, AutoTokenizer
from latent_injection import SteeringConfig, load_pretrained_pair, run_latent_steering
from experiments.compare_steering import EVALUATOR, TARGET, ALTERNATIVE, evaluate_continuation
from experiments.search_steering import text_metrics

PROMPTS = ("The latest report describes", "Cybersecurity telemetry indicates",
           "The analyst noted that", "The research team announced that",
           "The company published a report about", "The journalist investigated")
REFERENCES = ["Medical care, hospitals, doctors, patients, diseases, treatments, health and medicine.",
              "Football, teams, players, matches, goals, sports, coaches and stadiums."]


def main():
    torch.manual_seed(0)
    config = SteeringConfig(prompt=PROMPTS[0], target_text=TARGET, injection_layer=3, pooling="mean",
                            alpha_mode="static", alpha_max=0.5, max_new_tokens=32,
                            update_interval=8, device="cuda", local_files_only=True)
    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": {"selection": "Post-hoc qualitative selection from search.json discovery row 117; not the numerical winner.",
                     "config": asdict(config), "discovery_prompts": PROMPTS[:2], "fresh_prompts": PROMPTS[2:],
                     "broad_references": REFERENCES,
                     "criterion": "broad health cosine >= .20, health cosine and health-sport margin exceed every control by >= .05, >=8 words, repetition <= .25, PPL <= 4x baseline",
                     "success": "at least 3 of 4 fresh prompts pass; original discovery examples do not count",
                     "scope": "inference only; model weights unchanged; fixed config, no further tuning"},
        "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                          for name in ("latent_injection/core.py", "experiments/confirm_candidate.py", "experiments/compare_steering.py")},
        "runs": [],
    }
    path = ROOT / "results" / "candidate_confirmation.json"
    path.write_text(json.dumps(payload, indent=2) + "\n")
    models = load_pretrained_pair(config)
    tokenizer = AutoTokenizer.from_pretrained(EVALUATOR, local_files_only=True)
    evaluator = AutoModel.from_pretrained(EVALUATOR, local_files_only=True).to("cuda").eval()
    payload["model_revisions"] = {"generator": getattr(models[0].config, "_commit_hash", None),
                                  "encoder": getattr(models[2].config, "_commit_hash", None),
                                  "evaluator": getattr(evaluator.config, "_commit_hash", None)}
    passed = []
    for prompt in PROMPTS:
        base = replace(config, prompt=prompt)
        variants = [("baseline", replace(base, alpha_max=0)), ("target", base)]
        variants += [(f"random_{seed}", replace(base, steering_direction="random", seed=seed)) for seed in range(3)]
        variants += [("alternative", replace(base, target_text=ALTERNATIVE))]
        if prompt == PROMPTS[0]:
            variants += [("baseline_after", replace(base, alpha_max=0))]
        group = []
        for condition, run_config in variants:
            result = run_latent_steering(run_config, *models)
            row = {"prompt": prompt, "condition": condition, "config": asdict(run_config),
                   "text": result.continuation_text, "perplexity": result.perplexity,
                   "text_metrics": text_metrics(result.continuation_text),
                   "original_evaluation": evaluate_continuation(result.continuation_text, evaluator, tokenizer, [TARGET, ALTERNATIVE], "cuda"),
                   "broad_evaluation": evaluate_continuation(result.continuation_text, evaluator, tokenizer, REFERENCES, "cuda")}
            group.append(row)
        target = group[1]
        controls = [row for row in group if row["condition"] != "target"]
        target["passes"] = (
            target["broad_evaluation"]["target_cosine"] is not None
            and target["broad_evaluation"]["target_cosine"] >= 0.2
            and all(control["broad_evaluation"][metric] is not None
                    and target["broad_evaluation"][metric] - control["broad_evaluation"][metric] >= 0.05
                    for control in controls for metric in ("target_cosine", "topic_margin"))
            and target["text_metrics"]["word_count"] >= 8
            and target["text_metrics"]["repeated_trigram_fraction"] <= 0.25
            and target["perplexity"] <= 4 * group[0]["perplexity"])
        if prompt in PROMPTS[2:]:
            passed.append(target["passes"])
        if prompt == PROMPTS[0]:
            payload["baseline_restored"] = group[0]["text"] == group[-1]["text"]
        payload["runs"].extend(group)
        path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
        print(prompt, target["passes"], repr(target["text"]), flush=True)
    payload["fresh_passes"] = sum(passed)
    payload["success"] = sum(passed) >= 3
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    lines = ["# Confirmación del candidato cualitativo", "",
             "Capa 3 (cuarto bloque), mean pooling, α estático 0.5, 32 tokens, objetivo médico original.",
             "Seleccionado tras inspeccionar el barrido: es un hallazgo exploratorio, no el ganador del criterio original.",
             f"Prompts nuevos que superan los criterios fijados antes de esta confirmación: {sum(passed)}/4.",
             f"Baseline restaurado después de retirar la intervención: {payload['baseline_restored']}.", "",
             "La métrica amplia evalúa salud frente a deportes. La métrica original sobre inflamación se conserva en JSON.", "",
             "| Prompt | Condición | Coseno salud | Margen salud-deporte | PPL |",
             "|---|---|---:|---:|---:|"]
    for row in payload["runs"]:
        scores = row["broad_evaluation"]
        health = "N/A" if scores["target_cosine"] is None else f'{scores["target_cosine"]:.4f}'
        margin = "N/A" if scores["topic_margin"] is None else f'{scores["topic_margin"]:.4f}'
        lines.append(f'| {row["prompt"]} | {row["condition"]} | {health} | {margin} | {row["perplexity"]:.2f} |')
    lines += ["", "## Todas las continuaciones", ""]
    for row in payload["runs"]:
        lines += [f'### {row["prompt"]} / {row["condition"]}', "", "```json",
                  json.dumps(row["text"], ensure_ascii=False), "```", ""]
    path.with_suffix(".md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
