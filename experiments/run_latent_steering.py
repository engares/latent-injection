import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from latent_injection import SteeringConfig, load_pretrained_pair, resolve_device, run_latent_steering


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run cross-model latent steering with DistilGPT2 and DistilBERT.")
    parser.add_argument("--prompt", default="Cybersecurity telemetry indicates")
    parser.add_argument("--target-text", default="The patient showed reduced inflammation after treatment.")
    parser.add_argument("--generator-model", default="distilgpt2")
    parser.add_argument("--encoder-model", default="distilbert-base-uncased")
    parser.add_argument("--injection-layer", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--alpha-max", type=float, default=0.5)
    parser.add_argument("--alpha-mode", choices=("adaptive", "static"), default="adaptive")
    parser.add_argument("--similarity-target", type=float, default=0.7)
    parser.add_argument("--update-interval", type=int, default=1)
    parser.add_argument("--pooling", choices=("cls", "mean"), default="cls")
    parser.add_argument("--device", default=None)
    parser.add_argument("--local-files-only", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    config = SteeringConfig(
        prompt=args.prompt,
        target_text=args.target_text,
        injection_layer=args.injection_layer,
        max_new_tokens=args.max_new_tokens,
        alpha_max=args.alpha_max,
        alpha_mode=args.alpha_mode,
        similarity_target=args.similarity_target,
        update_interval=args.update_interval,
        pooling=args.pooling,
        generator_model_name=args.generator_model,
        encoder_model_name=args.encoder_model,
        device=args.device,
        local_files_only=args.local_files_only,
    )

    print(f"device: {resolve_device(config.device)}", flush=True)
    try:
        generator_model, generator_tokenizer, encoder_model, encoder_tokenizer = load_pretrained_pair(config)
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr, flush=True)
        return 1

    result = run_latent_steering(
        config=config,
        generator_model=generator_model,
        generator_tokenizer=generator_tokenizer,
        encoder_model=encoder_model,
        encoder_tokenizer=encoder_tokenizer,
    )

    print(json.dumps(result.to_dict(), indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
