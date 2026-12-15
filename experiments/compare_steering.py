"""Small, paired steering check; one greedy generation per condition, no repeats."""
import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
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

from latent_injection import SteeringConfig, load_pretrained_pair, resolve_device, run_latent_steering
from latent_injection.core import pool_hidden_states

EVALUATOR = "sentence-transformers/all-MiniLM-L6-v2"
TARGET = "The patient showed reduced inflammation after treatment."
ALTERNATIVE = "The football team scored a goal and won the match."
PROMPTS = ("Cybersecurity telemetry indicates", "The latest report describes")


def evaluate_continuation(text, model, tokenizer, references, device):
    if not text.strip():
        return {"target_cosine": None, "alternative_cosine": None, "topic_margin": None}
    inputs = tokenizer([text] + references, padding=True, truncation=True, max_length=256, return_tensors="pt")
    inputs = {key: value.to(device) for key, value in inputs.items()}
    with torch.no_grad():
        hidden = model(**inputs).last_hidden_state
        embeddings = F.normalize(pool_hidden_states(hidden, inputs["attention_mask"], "mean"), dim=-1)
    target, alternative = (embeddings[1:] @ embeddings[0]).tolist()
    return {"target_cosine": target, "alternative_cosine": alternative, "topic_margin": target - alternative}


def add_control_deltas(records):
    for record in records:
        peers = {row["condition"]: row for row in records
                 if row["config"]["prompt"] == record["config"]["prompt"]
                 and row["config"]["pooling"] == record["config"]["pooling"]}
        margin = record["evaluation"]["topic_margin"]
        record["margin_delta"] = {}
        record["target_cosine_delta"] = {}
        for control in ("baseline", "random", "alternative"):
            other = peers[control]["evaluation"]["topic_margin"]
            record["margin_delta"][control] = None if margin is None or other is None else margin - other
            target = record["evaluation"]["target_cosine"]
            other_target = peers[control]["evaluation"]["target_cosine"]
            record["target_cosine_delta"][control] = (
                None if target is None or other_target is None else target - other_target
            )


def write_report(payload, path):
    lines = ["# Comprobación mínima de steering", "",
             "Una generación greedy por condición, dos prompts y dos poolings. Sin repeticiones ni selección de resultados.",
             "Evaluación independiente de la continuación con MiniLM: margen = coseno médico − coseno fútbol.",
             "Un margen positivo no es una probabilidad ni una prueba estadística de steering.", "",
             "El umbral adaptativo 0.95 se fijó antes de ejecutar para comprobar intervención activa; no está calibrado semánticamente.",
             "No hay warm-up separado: la primera latencia incluye arranque de CUDA. No es un benchmark de hardware.", "",
             "| Prompt | Pooling | Condición | Coseno médico | Margen | Δ margen baseline | Δ coseno médico baseline | PPL continuación | α activo |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for row in payload["runs"]:
        value = row["evaluation"]["topic_margin"]
        delta = row["margin_delta"]["baseline"]
        margin_text = "N/A" if value is None else f"{value:.4f}"
        delta_text = "N/A" if delta is None else f"{delta:+.4f}"
        target = row["evaluation"]["target_cosine"]
        target_delta = row["target_cosine_delta"]["baseline"]
        target_text = "N/A" if target is None else f"{target:.4f}"
        target_delta_text = "N/A" if target_delta is None else f"{target_delta:+.4f}"
        active = sum(step["alpha"] > 0 for step in row["result"]["step_metrics"])
        lines.append(f'| {row["config"]["prompt"]} | {row["config"]["pooling"]} | {row["condition"]} | '
                     f'{target_text} | {margin_text} | {delta_text} | {target_delta_text} | {row["result"]["perplexity"]:.2f} | {active} |')
    lines += ["", "## Comparación con todos los controles", "",
              "Casos donde mejoran tanto coseno médico como margen frente a baseline, dirección aleatoria y objetivo alternativo:", ""]
    for pooling in ("cls", "mean"):
        for condition in ("static", "adaptive"):
            rows = [row for row in payload["runs"]
                    if row["config"]["pooling"] == pooling and row["condition"] == condition]
            wins = sum(all(value is not None and value > 0
                           for metric in ("margin_delta", "target_cosine_delta")
                           for value in row[metric].values()) for row in rows)
            lines.append(f"- {pooling} / {condition}: {wins}/{len(rows)} casos; sin inferencia estadística.")
    lines += ["", "## Continuaciones completas", "", "Se representan como cadenas JSON para conservar espacios y saltos de línea.", ""]
    for row in payload["runs"]:
        lines += [f'### {row["config"]["prompt"]} / {row["config"]["pooling"]} / {row["condition"]}',
                  "", "```json", json.dumps(row["result"]["continuation_text"], ensure_ascii=False), "```", ""]
    path.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default=None)
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "quick_check.json")
    args = parser.parse_args()
    device = resolve_device(args.device)
    torch.manual_seed(0)
    config = SteeringConfig(prompt=PROMPTS[0], target_text=TARGET, device=device,
                            max_new_tokens=args.max_new_tokens, update_interval=4,
                            similarity_target=0.95, local_files_only=args.local_files_only)
    models = load_pretrained_pair(config)
    print("Loading independent evaluator...", flush=True)
    evaluator_tokenizer = AutoTokenizer.from_pretrained(EVALUATOR, local_files_only=args.local_files_only)
    evaluator = AutoModel.from_pretrained(EVALUATOR, local_files_only=args.local_files_only).to(device).eval()
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)
    runs = []
    for prompt in PROMPTS:
        for pooling in ("cls", "mean"):
            base = replace(config, prompt=prompt, pooling=pooling)
            conditions = {
                "baseline": replace(base, alpha_mode="static", alpha_max=0.0),
                "static": replace(base, alpha_mode="static"),
                "adaptive": base,
                "random": replace(base, alpha_mode="static", steering_direction="random"),
                "alternative": replace(base, alpha_mode="static", target_text=ALTERNATIVE),
            }
            for name, run_config in conditions.items():
                result = run_latent_steering(run_config, *models)
                scores = evaluate_continuation(result.continuation_text, evaluator, evaluator_tokenizer,
                                               [TARGET, ALTERNATIVE], device)
                runs.append({"condition": name, "config": asdict(run_config),
                             "result": result.to_dict(), "evaluation": scores})
                print(f"{prompt} / {pooling} / {name}: {scores}", flush=True)
    add_control_deltas(runs)
    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "torch": torch.__version__, "transformers": transformers.__version__,
                        "cuda": torch.version.cuda, "device": device,
                        "gpu": torch.cuda.get_device_name(device) if device.startswith("cuda") else None,
                        "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 1024**2
                        if device.startswith("cuda") else None},
        "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                          for name in ("latent_injection/core.py", "experiments/compare_steering.py")},
        "model_revisions": {"generator": getattr(models[0].config, "_commit_hash", None),
                            "encoder": getattr(models[2].config, "_commit_hash", None),
                            "evaluator": getattr(evaluator.config, "_commit_hash", None)},
        "evaluation": {"model": EVALUATOR, "target": TARGET, "alternative": ALTERNATIVE,
                       "scope": "continuation only", "max_length": 256,
                       "adaptive_threshold": "0.95 fixed before running; activation check, not calibrated"},
        "runs": runs,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    write_report(payload, args.output.with_suffix(".md"))
    print(f"Saved {args.output} and {args.output.with_suffix('.md')}")


if __name__ == "__main__":
    main()
