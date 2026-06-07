import torch
from transformers import GPT2Tokenizer, GPT2LMHeadModel
from transformers import DistilBertTokenizer, DistilBertModel

device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device, flush=True)

tok = GPT2Tokenizer.from_pretrained("distilgpt2")
gpt = GPT2LMHeadModel.from_pretrained("distilgpt2").to(device).eval()

ids = tok.encode("Cybersecurity telemetry indicates", return_tensors="pt").to(device)

with torch.no_grad():
    for _ in range(8):
        outputs = gpt(ids)
        logits = outputs[0]
        next_id = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
        ids = torch.cat([ids, next_id], dim=1)

print("distilgpt2:", tok.decode(ids[0].tolist()), flush=True)


del gpt
torch.cuda.empty_cache()

tok2 = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")
bert = DistilBertModel.from_pretrained("distilbert-base-uncased").to(device).eval()

x2 = tok2.encode("Block suspicious login attempt.", return_tensors="pt").to(device)

with torch.no_grad():
    out = bert(x2)

print("distilbert hidden:", tuple(out[0].shape), flush=True)