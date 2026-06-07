import sys

import torch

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

GENERATOR_MODEL = "distilgpt2"
ENCODER_MODEL = "distilbert-base-uncased"
PROMPT = "Cybersecurity telemetry indicates"
TARGET_TEXT = "Block suspicious login attempt."
LOCAL_FILES_ONLY = False


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}", flush=True)

    try:
        generator_tokenizer = _from_pretrained(AutoTokenizer, GENERATOR_MODEL)
        if generator_tokenizer.pad_token is None and generator_tokenizer.eos_token is not None:
            generator_tokenizer.pad_token = generator_tokenizer.eos_token
        generator_model = _from_pretrained(AutoModelForCausalLM, GENERATOR_MODEL).to(device).eval()

        encoder_tokenizer = _from_pretrained(AutoTokenizer, ENCODER_MODEL)
        encoder_model = _from_pretrained(AutoModel, ENCODER_MODEL).to(device).eval()
    except Exception as exc:
        print(f"model load failed: {exc}", file=sys.stderr, flush=True)
        return 1

    input_ids = generator_tokenizer.encode(PROMPT, return_tensors="pt").to(device)
    with torch.no_grad():
        for _ in range(8):
            outputs = generator_model(input_ids=input_ids)
            logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
            next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            input_ids = torch.cat([input_ids, next_token], dim=-1)

    print("{}:".format(GENERATOR_MODEL), generator_tokenizer.decode(input_ids[0].tolist()), flush=True)

    encoder_inputs = encoder_tokenizer.encode(TARGET_TEXT, return_tensors="pt").to(device)
    with torch.no_grad():
        encoder_output = encoder_model(encoder_inputs)

    hidden_state = encoder_output.last_hidden_state if hasattr(encoder_output, "last_hidden_state") else encoder_output[0]
    print("distilbert hidden:", tuple(hidden_state.shape), flush=True)
    return 0


def _from_pretrained(loader, model_name):
    kwargs = {"use_fast": False} if loader is AutoTokenizer else {}
    if LOCAL_FILES_ONLY:
        kwargs["local_files_only"] = True
    try:
        return loader.from_pretrained(model_name, **kwargs)
    except TypeError:
        return loader.from_pretrained(model_name)


if __name__ == "__main__":
    raise SystemExit(main())
