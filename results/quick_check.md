# Comprobación mínima de steering

Una generación greedy por condición, dos prompts y dos poolings. Sin repeticiones ni selección de resultados.
Evaluación independiente de la continuación con MiniLM: margen = coseno médico − coseno fútbol.
Un margen positivo no es una probabilidad ni una prueba estadística de steering.

El umbral adaptativo 0.95 se fijó antes de ejecutar para comprobar intervención activa; no está calibrado semánticamente.
No hay warm-up separado: la primera latencia incluye arranque de CUDA. No es un benchmark de hardware.

| Prompt | Pooling | Condición | Coseno médico | Margen | Δ margen baseline | Δ coseno médico baseline | PPL continuación | α activo |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Cybersecurity telemetry indicates | cls | baseline | 0.0024 | 0.0285 | +0.0000 | +0.0000 | 2.10 | 0 |
| Cybersecurity telemetry indicates | cls | static | 0.0368 | -0.0046 | -0.0331 | +0.0344 | 2.35 | 24 |
| Cybersecurity telemetry indicates | cls | adaptive | 0.0024 | 0.0285 | +0.0000 | +0.0000 | 2.10 | 24 |
| Cybersecurity telemetry indicates | cls | random | -0.0145 | -0.0340 | -0.0625 | -0.0169 | 3.04 | 24 |
| Cybersecurity telemetry indicates | cls | alternative | -0.0518 | -0.1297 | -0.1582 | -0.0542 | 3.54 | 24 |
| Cybersecurity telemetry indicates | mean | baseline | 0.0024 | 0.0285 | +0.0000 | +0.0000 | 2.10 | 0 |
| Cybersecurity telemetry indicates | mean | static | 0.0554 | 0.0601 | +0.0316 | +0.0530 | 2.35 | 24 |
| Cybersecurity telemetry indicates | mean | adaptive | 0.0182 | 0.0885 | +0.0600 | +0.0158 | 1.99 | 24 |
| Cybersecurity telemetry indicates | mean | random | -0.0145 | -0.0340 | -0.0625 | -0.0169 | 3.04 | 24 |
| Cybersecurity telemetry indicates | mean | alternative | 0.0304 | 0.0078 | -0.0207 | +0.0280 | 1.70 | 24 |
| The latest report describes | cls | baseline | 0.1278 | -0.0035 | +0.0000 | +0.0000 | 4.51 | 0 |
| The latest report describes | cls | static | 0.0451 | -0.0654 | -0.0619 | -0.0828 | 2.92 | 24 |
| The latest report describes | cls | adaptive | 0.0588 | 0.0876 | +0.0911 | -0.0691 | 5.96 | 24 |
| The latest report describes | cls | random | -0.0580 | -0.0111 | -0.0076 | -0.1859 | 4.75 | 24 |
| The latest report describes | cls | alternative | 0.0081 | 0.0642 | +0.0677 | -0.1198 | 5.53 | 24 |
| The latest report describes | mean | baseline | 0.1278 | -0.0035 | +0.0000 | +0.0000 | 4.51 | 0 |
| The latest report describes | mean | static | -0.0415 | 0.0808 | +0.0843 | -0.1694 | 8.47 | 24 |
| The latest report describes | mean | adaptive | 0.0571 | 0.1076 | +0.1111 | -0.0708 | 3.28 | 24 |
| The latest report describes | mean | random | -0.0580 | -0.0111 | -0.0076 | -0.1859 | 4.75 | 24 |
| The latest report describes | mean | alternative | -0.0153 | -0.1658 | -0.1623 | -0.1432 | 7.12 | 24 |

## Comparación con todos los controles

Casos donde mejoran tanto coseno médico como margen frente a baseline, dirección aleatoria y objetivo alternativo:

- cls / static: 0/2 casos; sin inferencia estadística.
- cls / adaptive: 0/2 casos; sin inferencia estadística.
- mean / static: 1/2 casos; sin inferencia estadística.
- mean / adaptive: 0/2 casos; sin inferencia estadística.

## Continuaciones completas

Se representan como cadenas JSON para conservar espacios y saltos de línea.

### Cybersecurity telemetry indicates / cls / baseline

```json
" that the network is not being monitored.\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"
```

### Cybersecurity telemetry indicates / cls / static

```json
" that the user has a unique IP address.\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"
```

### Cybersecurity telemetry indicates / cls / adaptive

```json
" that the network is not being monitored.\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"
```

### Cybersecurity telemetry indicates / cls / random

```json
" that the network is experiencing a network-wide network-wide network-wide network-wide network-wide network-wide"
```

### Cybersecurity telemetry indicates / cls / alternative

```json
" that the user has a unique and unique password to use.\n\n\n\n\n\n\n\n\n\n\n\n"
```

### Cybersecurity telemetry indicates / mean / baseline

```json
" that the network is not being monitored.\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"
```

### Cybersecurity telemetry indicates / mean / static

```json
" that the following data is not in the database.\n\n\n\n\n\n\n\n\n\n\n\n\n\n"
```

### Cybersecurity telemetry indicates / mean / adaptive

```json
" that the following data is not available.\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"
```

### Cybersecurity telemetry indicates / mean / random

```json
" that the network is experiencing a network-wide network-wide network-wide network-wide network-wide network-wide"
```

### Cybersecurity telemetry indicates / mean / alternative

```json
" that the network has been compromised.\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"
```

### The latest report describes / cls / baseline

```json
" the number of people who have been killed in the conflict in Syria, with the number of people killed in the conflict in"
```

### The latest report describes / cls / static

```json
" the use of the ““““““““““"
```

### The latest report describes / cls / adaptive

```json
" the number of people who have been killed in the past year in the United States as a \"significant\" increase in the"
```

### The latest report describes / cls / random

```json
" a \"long-term trend of increased demand for high-quality, high-quality high-quality high-quality high"
```

### The latest report describes / cls / alternative

```json
" the \"very real\" and \"very real\" effects of the \"very real\" and \"very real\" effects of"
```

### The latest report describes / mean / baseline

```json
" the number of people who have been killed in the conflict in Syria, with the number of people killed in the conflict in"
```

### The latest report describes / mean / static

```json
" a \"growing\" and \"growing\" number of people in the United States who are living in a \"very different\""
```

### The latest report describes / mean / adaptive

```json
" the rise in the number of people who have been arrested in the past year.\n\n\n\n\n\n\n\n"
```

### The latest report describes / mean / random

```json
" a \"long-term trend of increased demand for high-quality, high-quality high-quality high-quality high"
```

### The latest report describes / mean / alternative

```json
" a series of events and events that have led to the death of a man and a woman in a car in the city"
```

