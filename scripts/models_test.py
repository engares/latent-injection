import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModel

device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device)

tok = AutoTokenizer.from_pretrained("distilgpt2")
gpt = AutoModelForCausalLM.from_pretrained("distilgpt2").to(device).eval()

x = tok("Cybersecurity telemetry indicates", return_tensors="pt").to(device)

with torch.no_grad():
    y = gpt.generate(**x, max_new_tokens=24, do_sample=False)

print(tok.decode(y[0], skip_special_tokens=True))

tok2 = AutoTokenizer.from_pretrained("distilbert-base-uncased")
bert = AutoModel.from_pretrained("distilbert-base-uncased").to(device).eval()

x2 = tok2("Block suspicious login attempt.", return_tensors="pt").to(device)

with torch.no_grad():
    out = bert(**x2)

print("distilbert hidden:", tuple(out.last_hidden_state.shape))