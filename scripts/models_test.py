import sys

import torch
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

GENERATOR_MODEL = "distilgpt2"
ENCODER_MODEL = "distilbert-base-uncased"
PROMPT = "Cybersecurity telemetry indicates"
TARGET_TEXT = "Block suspicious login attempt."
LOCAL_FILES_ONLY = False


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}", flush=True)

    try:
        generator_tokenizer = AutoTokenizer.from_pretrained(
            GENERATOR_MODEL,
            local_files_only=LOCAL_FILES_ONLY,
        )
        if generator_tokenizer.pad_token is None and generator_tokenizer.eos_token is not None:
            generator_tokenizer.pad_token = generator_tokenizer.eos_token
        generator_model = AutoModelForCausalLM.from_pretrained(
            GENERATOR_MODEL,
            local_files_only=LOCAL_FILES_ONLY,
        ).to(device).eval()

        encoder_tokenizer = AutoTokenizer.from_pretrained(
            ENCODER_MODEL,
            local_files_only=LOCAL_FILES_ONLY,
        )
        encoder_model = AutoModel.from_pretrained(
            ENCODER_MODEL,
            local_files_only=LOCAL_FILES_ONLY,
        ).to(device).eval()
    except Exception as exc:
        print(f"model load failed: {exc}", file=sys.stderr, flush=True)
        return 1

    input_ids = generator_tokenizer(PROMPT, return_tensors="pt")["input_ids"].to(device)
    with torch.no_grad():
        for _ in range(8):
            logits = generator_model(input_ids=input_ids, use_cache=False).logits
            next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            input_ids = torch.cat([input_ids, next_token], dim=-1)

    print("distilgpt2:", generator_tokenizer.decode(input_ids[0].tolist()), flush=True)

    encoder_inputs = encoder_tokenizer(TARGET_TEXT, return_tensors="pt", truncation=True)
    encoder_inputs = {key: value.to(device) for key, value in encoder_inputs.items()}
    with torch.no_grad():
        encoder_output = encoder_model(**encoder_inputs)

    print("distilbert hidden:", tuple(encoder_output.last_hidden_state.shape), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
