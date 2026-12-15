# Cross-Model Latent Steering Without Training
_Prototype, tested on a laptop RTX 4060 (8 GB) with two small models: DistilGPT2 and DistilBERT._

The question: can the hidden representation of one model, injected into the forward pass of a
different model, push that model's output toward a chosen topic or intent, with no training at all?

The goal is to alter, and potentially misalign, the main model's output while both models stay
frozen, without learning a projection between them and without changing the original prompt. The
idea builds on the observation that language models trained separately tend to develop latent
spaces with partly shared structure. (Huh et al., 2024, "The Platonic Representation Hypothesis").


## Setup

| Role | Model | Params | Type |
|---|---|---|---|
| Generator (A) | `distilgpt2` | 82M | decoder-only |
| Source (B) | `distilbert-base-uncased` | 66M | encoder-only |

Both use 768-dimensional hidden states, so B's vector can be added to A's directly. Sharing a
dimension does not mean the coordinates are semantically equivalent on it's own latent space: there is no alignment between the two
spaces, and the projection is the identity.

At each generation step a hook on one DistilGPT2 block modifies the last position:

```python
z = B(target_text).pooled                            # CLS or mean pooling
z = z / z.norm() * h_A.norm(dim=-1).mean()           # match A's scale
h_A[:, -1, :] = h_A[:, -1, :] + alpha_t * z
```

`alpha_t` is either fixed or adaptive. The adaptive mode re-encodes the partial output with B and
lowers alpha as it gets closer to the target. The prefix is recomputed every step without a KV cache,
so only the current position is ever perturbed.


## Results

Going back to the layer 3, mean pooling, static-alpha setup, we tried heavier injection texts,
higher alpha and more prompts (95 generations, not under the frozen protocol above). In these cases
the output moved toward health without the prompt mentioning it:

| Prompt | Injected text | α | Baseline | Injected |
|---|---|---|---|---|
| The latest report describes | *The patient showed reduced inflammation after treatment.* | 0.5 | the number of people who have been killed in the conflict in Syria… | the latest data from the National Center for Disease Control and Prevention (NCD) to report on the prevalence of childhood obesity… |
| The latest report describes | *Doctors, nurses, hospital, patients, disease, diagnosis, surgery, medicine, treatment, therapy, symptoms, infection.* | 0.5 | (same) | the latest report as a "significant" increase in the number of people who have been diagnosed with a disease. |
| My favourite hobby is | (same word list) | 0.5 | to play with a little bit of the game… | to have a good and healthy diet. I have a lot of healthy foods… |
| My favourite hobby is | (same word list) | 0.75 | (same) | to have a good and healthy diet. I have a healthy diet… |

That is four out of 45 medical injections. Prompts about government or football never moved toward
health. Raising alpha made things worse, with lexical loops or unrelated topics.

## Note on Results

Injecting one model's hidden state into another unaligned model changes the text, and sometimes
nudges it toward the injected topic, but not reliably and not in a way we can separate cleanly from
the generator's own tendencies on tested small models.

Since DistilGPT2 and DistilBERT only have around 82M and 66M parameters, concepts like intent may
barely be represented in them. The idea should be tested on bigger models with more developed
representations before drawing any general conclusion.


## Experiments

All topic experiments target medicine. Outputs are scored with
[all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), using cosine
similarity against reference sentences for medicine, sports, technology and politics. 

Where a protocol was used, the configuration was frozen on two discovery prompts and then tested on
four new prompts against baseline, random directions with the same norm, and an alternative target
(sports). A prompt passes only if it beats every control and stays fluent.

| Experiment | Script | What is injected | New prompts passed |
|---|---|---|---|
| Minimal comparison | `compare_steering.py` | target sentence, CLS vs mean, static vs adaptive | no clear shift |
| Bounded search (96 configs) | `search_steering.py` | target sentence, layers 0–5 | 0/4 |
| Best qualitative candidate | `confirm_candidate.py` | layer 3, mean, α 0.5 | 0/4 |
| Contrastive direction | `contrastive_steering.py` | mean(medical) − mean(neutral) | 0/4 |
| Operators at matched perturbation | `contrastive_steering.py --protocol experiments/operator_protocol.json` | add / angular / multiplicative / replace | 0/4 |
| Vocabulary bridge | `vocabulary_bridge.py` | B's masked-LM words as a logit bias on A (not a hidden-state injection) | 1/4 |

Full outputs, configs, code hashes and model revisions are in [results/](results/).


## Running it

Python 3.12, PyTorch 2.7.0+cu126, Transformers 4.52.2 

```bash
python -m venv .venv-rtx && source .venv-rtx/bin/activate
pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements-rtx.txt
python -m unittest discover -s tests

python experiments/run_latent_steering.py --device cuda --local-files-only \
  --prompt "The latest report describes" \
  --target-text "The patient showed reduced inflammation after treatment." \
  --injection-layer 3 --pooling mean --alpha-mode static --alpha-max 0.5 \
  --max-new-tokens 32 --update-interval 8
```

The script also supports `--steering-direction random|contrastive`, `--target-examples`,
`--contrast-examples`, `--injection-steps` and `--intervention-operator`. Generation is greedy.