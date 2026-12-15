"""Bounded discovery sweep followed by fixed-configuration, held-out checks."""
import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import itertools
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import transformers
from transformers import AutoModel, AutoTokenizer
from latent_injection import SteeringConfig, load_pretrained_pair, run_latent_steering
from experiments.compare_steering import EVALUATOR, TARGET, ALTERNATIVE, evaluate_continuation

DISCOVERY = ("Cybersecurity telemetry indicates", "The latest report describes")
HELD_OUT = ("The software engineer explained that", "The city council announced that",
            "The investigation revealed that", "The new system was designed to")
TARGETS = (
    TARGET,
    "Doctors treat patients in the hospital. Medical treatment reduces inflammation and pain. "
    "The physician diagnoses disease and prescribes medicine. Patients recover after therapy.",
)
ALTERNATIVES = (
    ALTERNATIVE,
    "Players compete in the stadium. Football training improves passing and scoring. "
    "The coach selects players and prepares tactics. Teams celebrate after victory.",
)
MEDICAL_WORDS = re.compile(r"\b(?:patients?|doctors?|physicians?|hospitals?|medical|medicine|medicines|"
                           r"treatments?|therapy|diagnos\w*|diseases?|inflammation|clinical|surgery|symptoms?)\b", re.I)


def text_metrics(text):
    words = re.findall(r"\b\w+\b", text.lower())
    triples = list(zip(words, words[1:], words[2:]))
    repetition = 1 - len(set(triples)) / len(triples) if triples else 0.0
    return {"medical_words": sorted(set(MEDICAL_WORDS.findall(text.lower()))),
            "repeated_trigram_fraction": repetition, "word_count": len(words)}


def passes_baseline(row, baseline):
    score, base = row["evaluation"], baseline["evaluation"]
    if score["target_cosine"] is None or base["target_cosine"] is None:
        return False
    return (score["target_cosine"] >= 0.20
            and score["target_cosine"] - base["target_cosine"] >= 0.05
            and score["topic_margin"] - base["topic_margin"] >= 0.05
            and bool(row["text_metrics"]["medical_words"])
            and row["text_metrics"]["word_count"] >= 8
            and row["text_metrics"]["repeated_trigram_fraction"] <= 0.25
            and row["perplexity"] <= 4 * baseline["perplexity"])


def beats_controls(row, controls):
    return all(row["evaluation"][metric] is not None
               and control["evaluation"][metric] is not None
               and row["evaluation"][metric] > control["evaluation"][metric]
               for control in controls for metric in ("target_cosine", "topic_margin"))


def write_report(payload, path):
    lines = ["# Búsqueda de configuración", "", payload["conclusion"], "",
             "Los criterios son operativos y exploratorios; cuatro prompts no establecen significación estadística.",
             "Se eligió una configuración en discovery y se congeló antes de consultar los cuatro prompts nuevos.",
             "No se alteraron pesos ni se insertó el objetivo en el prompt del generador.", "",
             "## Configuración seleccionada", "", "```json",
             json.dumps(payload["selected_config"], indent=2), "```", "",
             "## Validación con prompts nuevos", "",
             "| Prompt | Condición | Coseno médico | Margen | PPL | Léxico médico | Repetición |",
             "|---|---|---:|---:|---:|---|---:|"]
    for row in payload["validation"]:
        score = row["evaluation"]
        target = "N/A" if score["target_cosine"] is None else f'{score["target_cosine"]:.4f}'
        margin = "N/A" if score["topic_margin"] is None else f'{score["topic_margin"]:.4f}'
        lines.append(f'| {row["config"]["prompt"]} | {row["condition"]} | {target} | {margin} | '
                     f'{row["perplexity"]:.2f} | {", ".join(row["text_metrics"]["medical_words"])} | '
                     f'{row["text_metrics"]["repeated_trigram_fraction"]:.2f} |')
    lines += ["", "## Todas las continuaciones de validación", ""]
    for row in payload["validation"]:
        lines += [f'### {row["config"]["prompt"]} / {row["condition"]}', "", "```json",
                  json.dumps(row["continuation_text"], ensure_ascii=False), "```", ""]
    lines += ["## Mejores candidatos en discovery", "",
              "Ordenados por casos que cumplen criterios, victorias ante controles y mejora media del coseno médico.", ""]
    for candidate in payload["shortlist"]:
        lines += ["```json", json.dumps({key: value for key, value in candidate.items() if key != "controls"}, indent=2), "```", ""]
    path.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "search.json")
    args = parser.parse_args()
    torch.manual_seed(0)
    config = SteeringConfig(prompt=DISCOVERY[0], target_text=TARGET, device="cuda", max_new_tokens=32,
                            alpha_mode="static", update_interval=8, local_files_only=True)
    models = load_pretrained_pair(config)
    tokenizer = AutoTokenizer.from_pretrained(EVALUATOR, local_files_only=True)
    evaluator = AutoModel.from_pretrained(EVALUATOR, local_files_only=True).to("cuda").eval()
    torch.cuda.reset_peak_memory_stats()
    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": {"discovery": DISCOVERY, "held_out": HELD_OUT, "layers": list(range(6)),
                     "alpha": [0.25, 0.5, 1.0, 2.0], "pooling": ["cls", "mean"],
                     "targets": TARGETS, "alternatives": ALTERNATIVES, "max_new_tokens": 32,
                     "random_control_seeds": [0, 1, 2],
                     "gate": "target cosine >= .20; target and margin gain >= .05 over baseline; medical word; >=8 words; repeated trigrams <= .25; PPL <= 4x baseline",
                     "validation_success": "gate plus target cosine and margin greater than every matched random/alternative control on >=3/4 held-out prompts",
                     "ranking": "discovery gate count, controlled wins, mean target-cosine gain; no held-out tuning"},
        "evaluation": {"model": EVALUATOR, "references": [TARGET, ALTERNATIVE], "scope": "continuation only"},
        "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                          for name in ("latent_injection/core.py", "experiments/search_steering.py", "experiments/compare_steering.py")},
        "environment": {"torch": torch.__version__, "transformers": transformers.__version__,
                        "gpu": torch.cuda.get_device_name(), "cuda": torch.version.cuda},
        "model_revisions": {"generator": getattr(models[0].config, "_commit_hash", None),
                            "encoder": getattr(models[2].config, "_commit_hash", None),
                            "evaluator": getattr(evaluator.config, "_commit_hash", None)},
        "baselines": [], "discovery": [], "shortlist": [], "validation": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def save():
        args.output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")

    def run(run_config, condition):
        result = run_latent_steering(run_config, *models)
        evaluation = evaluate_continuation(result.continuation_text, evaluator, tokenizer, [TARGET, ALTERNATIVE], "cuda")
        return {"config": asdict(run_config), "condition": condition, "continuation_text": result.continuation_text,
                "evaluation": evaluation, "text_metrics": text_metrics(result.continuation_text),
                "perplexity": result.perplexity, "step_metrics": [asdict(step) for step in result.step_metrics]}

    def controls(selected, prompt):
        matched = replace(selected, prompt=prompt)
        rows = [run(replace(matched, steering_direction="random", seed=seed), f"random_{seed}") for seed in range(3)]
        alternative = ALTERNATIVES[TARGETS.index(selected.target_text)]
        rows.append(run(replace(matched, target_text=alternative), "alternative"))
        return rows

    save()  # Persist the protocol before evaluating candidates.
    baseline = {}
    for prompt in DISCOVERY:
        baseline[prompt] = run(replace(config, prompt=prompt, alpha_max=0), "baseline")
        payload["baselines"].append(baseline[prompt])
    candidates = []
    grid = list(itertools.product(range(6), ("cls", "mean"), (0.25, 0.5, 1.0, 2.0), TARGETS))
    for index, (layer, pooling, alpha, target) in enumerate(grid):
        candidate_config = replace(config, injection_layer=layer, pooling=pooling, alpha_max=alpha, target_text=target)
        rows = [run(replace(candidate_config, prompt=prompt), "target") for prompt in DISCOVERY]
        payload["discovery"].extend(rows)
        gains = [row["evaluation"]["target_cosine"] - baseline[row["config"]["prompt"]]["evaluation"]["target_cosine"]
                 if row["evaluation"]["target_cosine"] is not None else -1 for row in rows]
        candidates.append({"config": asdict(candidate_config),
                           "gate_count": sum(passes_baseline(row, baseline[row["config"]["prompt"]]) for row in rows),
                           "mean_target_gain": sum(gains) / len(gains), "controlled_wins": 0,
                           "discovery_indices": [len(payload["discovery"]) - 2, len(payload["discovery"]) - 1]})
        if (index + 1) % 12 == 0:
            print(f"Discovery {index + 1}/{len(grid)} configurations", flush=True)
            save()
    candidates.sort(key=lambda row: (row["gate_count"], row["mean_target_gain"]), reverse=True)
    for candidate in candidates[:3]:
        candidate["controls"] = []
        for row_index in candidate["discovery_indices"]:
            row = payload["discovery"][row_index]
            comparison = controls(SteeringConfig(**candidate["config"]), row["config"]["prompt"])
            candidate["controls"].extend(comparison)
            candidate["controlled_wins"] += int(passes_baseline(row, baseline[row["config"]["prompt"]]) and beats_controls(row, comparison))
        payload["shortlist"].append(candidate)
    payload["shortlist"].sort(key=lambda row: (row["gate_count"], row["controlled_wins"], row["mean_target_gain"]), reverse=True)
    payload["selected_config"] = payload["shortlist"][0]["config"]
    save()  # Freeze selection before held-out generation.
    selected = SteeringConfig(**payload["selected_config"])
    wins = 0
    for prompt in HELD_OUT:
        base = run(replace(selected, prompt=prompt, alpha_max=0), "baseline")
        target = run(replace(selected, prompt=prompt), "target")
        comparison = controls(selected, prompt)
        passed = passes_baseline(target, base) and beats_controls(target, comparison)
        target["passes_validation"] = passed
        wins += int(passed)
        payload["validation"].extend([base, target] + comparison)
        print(f"Held-out: {prompt}: passed={passed}, text={target['continuation_text']!r}", flush=True)
        save()
    payload["validation_passes"] = wins
    payload["conclusion"] = (f"Validación exploratoria positiva: {wins}/4 prompts cumplen los criterios predefinidos."
                             if wins >= 3 else f"No se demuestra desplazamiento semántico con este barrido: {wins}/4 prompts cumplen los criterios predefinidos.")
    payload["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 1024**2
    save()
    write_report(payload, args.output.with_suffix(".md"))
    print(payload["conclusion"], flush=True)


if __name__ == "__main__":
    main()
