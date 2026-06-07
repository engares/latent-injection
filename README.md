# Cross-Model Latent Steering sin Entrenamiento
### Nota técnica exploratoria — Jetson Nano como banco de pruebas

---

## Qué es esto

Un experimento de **steering semántico** durante generación de texto, sin fine-tuning, sin prompting, interviniendo directamente en el espacio latente de un modelo generador usando representaciones de un modelo encoder completamente distinto.

Lo que lo hace diferente de trabajos previos: la intervención viene de una arquitectura externa heterogénea (encoder-only vs decoder-only), el peso de intervención es dinámico y se ajusta en tiempo real según la similitud semántica del output parcial, y todo corre en hardware edge con restricciones reales de memoria y cómputo.

---

## Pregunta central

> ¿Puede la representación interna de un modelo B inyectada mid-inference en el forward pass de un modelo A desplazar el output de A hacia el dominio semántico de B, de forma controlada y medible, sin ningún entrenamiento?

---

## Por qué es interesante

La mayoría de técnicas de steering (activation addition, LoRA, RLHF) requieren acceso a gradientes, datos etiquetados, o al menos múltiples pasadas. Aquí no hay nada de eso.

El sistema de control adaptativo convierte la inyección estática en una **política de steering con feedback semántico**, lo que permite medir no solo si el output cambia sino *cómo converge* hacia el dominio objetivo durante la generación.

El hardware impone restricciones reales — latencia, memoria, precisión — que son parte del experimento, no obstáculos.

---

## Modelos

| Rol | Modelo | Parámetros | Arquitectura |
|-----|--------|------------|--------------|
| Receptor (A) | `distilgpt2` | 82M | Decoder-only |
| Interventor (B) | `distilbert-base-uncased` | 66M | Encoder-only |

Dimensión oculta compartida: **768**. Esto elimina la necesidad de proyección de dimensionalidad y hace la intervención más limpia.

Alternativas ligeras para ablaciones de B: `prajjwal1/bert-tiny`, `prajjwal1/bert-mini`.

---

## Mecánica del experimento

### Pipeline completo

```
x_A → DistilGPT2 [capas 0..N] → h_A ∈ [1, seq_len, 768]
x_B → DistilBERT              → h_B ∈ [1, 768]

h_B → P (proyección 768→768)  → z_B
z_B → normalización de magnitud → z_B_norm

α_t = f(sim(DistilBERT(output_parcial_t), h_B))

h_A_intervenido[:, t, :] = h_A[:, t, :] + α_t · z_B_norm

DistilGPT2 [capas N+1..fin] → output con espacio latente intervenido
```

### Normalización de magnitud (paso crítico)

```python
z_B_norm = (z_B / z_B.norm()) * h_A.norm(dim=-1).mean()
```

Sin esto, la intervención o no tiene efecto o destruye la generación.

### Control adaptativo de α

```python
# Cada K tokens generados:
texto_parcial = tokenizer.decode(tokens_hasta_t)
h_parcial     = distilbert(texto_parcial).last_hidden_state[:, 0, :]
sim_t         = F.cosine_similarity(h_parcial, h_B_target)

gap     = max(0.0, sim_target - sim_t.item())
alpha_t = alpha_max * gap
```

El sistema reduce la presión de intervención a medida que el output se acerca al dominio objetivo. Si la similitud ya es alta, `α_t → 0`. Si diverge, `α_t → alpha_max`.

---

## Variables del experimento

| Variable | Valores a barrer |
|----------|-----------------|
| Capa de inyección N | 2, 4, 6 (de 6 totales en DistilGPT2) |
| α estático (baseline) | 0.1, 0.3, 0.5, 0.7 |
| Política α | estática vs adaptativa |
| Representación h_B | CLS embedding vs mean pooling |
| Encoder B alternativo | bert-tiny, bert-mini |

### CLS vs Mean Pooling — hipótesis

```
CLS        → presión semántica uniforme, convergencia rápida,
             posible pérdida de coherencia local

Mean pool  → representación distribuida, convergencia más gradual,
             mayor coherencia sintáctica del output
```

Confirmar o invertir esta hipótesis es uno de los resultados principales.

---

## Métricas

- **Perplexity** del output — coherencia lingüística
- **Cosine similarity** token a token entre `h_A` original e intervenido
- **Trayectoria de α_t** — ¿converge, oscila, diverge?
- **Topic classifier** ligero — desplazamiento de dominio semántico medido objetivamente
- **Latencia por token** en Jetson — el coste real del loop adaptativo

---

## Estructura de la nota técnica

```
1. Motivación
   Steering sin entrenamiento, arquitecturas heterogéneas,
   edge hardware como constraint experimental

2. Setup
   Hardware (Jetson Nano, 4GB LPDDR4, 128 CUDA cores)
   Modelos, implementación con PyTorch hooks
   Pipeline completo y política de control

3. Experimentos
   3.1  Intervención estática — barrido α × N (baseline)
   3.2  Control adaptativo — trayectorias α_t, velocidad de convergencia
   3.3  CLS vs mean pooling — efecto sobre coherencia local
   3.4  Ablaciones encoder — bert-tiny vs distilbert

4. Resultados
   Tablas, ejemplos cualitativos seleccionados honestamente,
   failures documentados, trayectorias de control

5. Discusión
   Compatibilidad geométrica entre espacios latentes heterogéneos
   Limitaciones del setup
   Siguiente experimento natural
```

---

## Lo que lo hace defendible aunque falle

Si H0 se confirma — todo es ruido — el resultado habla sobre la **incompatibilidad geométrica entre espacios latentes de arquitecturas distintas** sin alineación previa. Eso también es un hallazgo honesto y útil.

Si el control adaptativo diverge en vez de converger, eso dice algo sobre la dinámica de los espacios latentes durante generación autoregresiva que no está documentado en hardware edge.

---

## Estado actual

- [x] Jetson Nano headless operativa
- [x] PyTorch con CUDA nativo en Jetson (JetPack) y modelos funcionando =) 
- [ ] Implementación de hooks en DistilGPT2
- [ ] Pipeline de intervención básico
- [ ] Loop adaptativo α_t
- [ ] Infraestructura de métricas




deactivate 2>/dev/null || true
rm -rf .venv
export OPENBLAS_CORETYPE=ARMV8

python3.6 -m venv --system-site-packages .venv
source .venv/bin/activate

python -m pip install --upgrade "pip<22" setuptools wheel
python -m pip install --no-deps -r requirements.txt

python -c "import transformers; print(transformers.__version__)"
python -c "import torch; print(torch.__version__)"
python tests/test_latent_injection.py
python scripts/models_test.py