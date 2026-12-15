# Búsqueda de configuración

No se demuestra desplazamiento semántico con este barrido: 0/4 prompts cumplen los criterios predefinidos.

Los criterios son operativos y exploratorios; cuatro prompts no establecen significación estadística.
Se eligió una configuración en discovery y se congeló antes de consultar los cuatro prompts nuevos.
No se alteraron pesos ni se insertó el objetivo en el prompt del generador.

## Configuración seleccionada

```json
{
  "prompt": "Cybersecurity telemetry indicates",
  "target_text": "The patient showed reduced inflammation after treatment.",
  "injection_layer": 0,
  "max_new_tokens": 32,
  "alpha_max": 0.25,
  "alpha_mode": "static",
  "similarity_target": 0.7,
  "update_interval": 8,
  "pooling": "cls",
  "generator_model_name": "distilgpt2",
  "encoder_model_name": "distilbert-base-uncased",
  "device": "cuda",
  "local_files_only": true,
  "steering_direction": "target",
  "seed": 0
}
```

## Validación con prompts nuevos

| Prompt | Condición | Coseno médico | Margen | PPL | Léxico médico | Repetición |
|---|---|---:|---:|---:|---|---:|
| The software engineer explained that | baseline | -0.0090 | -0.0334 | 3.27 |  | 0.10 |
| The software engineer explained that | target | -0.0116 | -0.0381 | 3.72 |  | 0.35 |
| The software engineer explained that | random_0 | 0.0493 | 0.0708 | 3.04 |  | 0.00 |
| The software engineer explained that | random_1 | -0.0090 | -0.0334 | 3.27 |  | 0.10 |
| The software engineer explained that | random_2 | -0.0116 | -0.0381 | 3.72 |  | 0.35 |
| The software engineer explained that | alternative | -0.0116 | -0.0381 | 3.72 |  | 0.35 |
| The city council announced that | baseline | -0.0434 | 0.0162 | 2.43 |  | 0.00 |
| The city council announced that | target | 0.1031 | 0.1464 | 2.69 |  | 0.00 |
| The city council announced that | random_0 | -0.0801 | -0.0316 | 2.65 |  | 0.13 |
| The city council announced that | random_1 | 0.1031 | 0.1464 | 2.69 |  | 0.00 |
| The city council announced that | random_2 | -0.0801 | -0.0316 | 2.65 |  | 0.13 |
| The city council announced that | alternative | 0.1031 | 0.1464 | 2.69 |  | 0.00 |
| The investigation revealed that | baseline | 0.0768 | -0.0420 | 3.13 |  | 0.00 |
| The investigation revealed that | target | 0.1380 | 0.0877 | 2.31 |  | 0.00 |
| The investigation revealed that | random_0 | 0.0723 | -0.0482 | 4.14 |  | 0.00 |
| The investigation revealed that | random_1 | 0.0768 | -0.0420 | 3.13 |  | 0.00 |
| The investigation revealed that | random_2 | 0.0452 | -0.0340 | 2.68 |  | 0.00 |
| The investigation revealed that | alternative | 0.0768 | -0.0420 | 3.13 |  | 0.00 |
| The new system was designed to | baseline | -0.0294 | -0.0346 | 2.08 |  | 0.00 |
| The new system was designed to | target | -0.0294 | -0.0346 | 2.08 |  | 0.00 |
| The new system was designed to | random_0 | -0.0115 | -0.0464 | 2.66 |  | 0.63 |
| The new system was designed to | random_1 | -0.0635 | -0.0821 | 2.66 |  | 0.00 |
| The new system was designed to | random_2 | -0.0294 | -0.0346 | 2.08 |  | 0.00 |
| The new system was designed to | alternative | -0.0294 | -0.0346 | 2.08 |  | 0.00 |

## Todas las continuaciones de validación

### The software engineer explained that / baseline

```json
" the software is not a \"real\" product, but rather a \"real\" product.\n\n\n\n\n\n\n\n\n\n\n\n\n\n"
```

### The software engineer explained that / target

```json
" the software is not a \"real\" product, but rather a \"real\" product.\n\n\n\n\n\"The software is not a real product,"
```

### The software engineer explained that / random_0

```json
" the company is working on a new version of the software, which will be available for download in the coming weeks.\n\n\n\n\n\n\n\n\n"
```

### The software engineer explained that / random_1

```json
" the software is not a \"real\" product, but rather a \"real\" product.\n\n\n\n\n\n\n\n\n\n\n\n\n\n"
```

### The software engineer explained that / random_2

```json
" the software is not a \"real\" product, but rather a \"real\" product.\n\n\n\n\n\"The software is not a real product,"
```

### The software engineer explained that / alternative

```json
" the software is not a \"real\" product, but rather a \"real\" product.\n\n\n\n\n\"The software is not a real product,"
```

### The city council announced that / baseline

```json
" it will begin a new $1.5 million project in the coming months.\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"
```

### The city council announced that / target

```json
" it will begin a new phase of the city's new transit system in the coming months.\n\n\n\n\n\n\n\n\n\n\n\n\n\n"
```

### The city council announced that / random_0

```json
" it will begin a $1.5 million bond program to pay for the $1.5 million bond.\n\n\n\n\n\n\n\n\n\n"
```

### The city council announced that / random_1

```json
" it will begin a new phase of the city's new transit system in the coming months.\n\n\n\n\n\n\n\n\n\n\n\n\n\n"
```

### The city council announced that / random_2

```json
" it will begin a $1.5 million bond program to pay for the $1.5 million bond.\n\n\n\n\n\n\n\n\n\n"
```

### The city council announced that / alternative

```json
" it will begin a new phase of the city's new transit system in the coming months.\n\n\n\n\n\n\n\n\n\n\n\n\n\n"
```

### The investigation revealed that / baseline

```json
" the FBI had been investigating the death of a man who was shot in the head by a police officer.\n\n\n\n\n\n\n\n\n\n\n"
```

### The investigation revealed that / target

```json
" the FBI had been investigating the death of a former FBI agent.\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"
```

### The investigation revealed that / random_0

```json
" the FBI had been investigating the death of a man who was shot in the head by a police officer in the early hours of the morning.\n\n\n\n"
```

### The investigation revealed that / random_1

```json
" the FBI had been investigating the death of a man who was shot in the head by a police officer.\n\n\n\n\n\n\n\n\n\n\n"
```

### The investigation revealed that / random_2

```json
" the company had been involved in a number of fraud and fraud cases in the past.\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"
```

### The investigation revealed that / alternative

```json
" the FBI had been investigating the death of a man who was shot in the head by a police officer.\n\n\n\n\n\n\n\n\n\n\n"
```

### The new system was designed to / baseline

```json
" allow users to access the data they want to access.\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"
```

### The new system was designed to / target

```json
" allow users to access the data they want to access.\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"
```

### The new system was designed to / random_0

```json
" allow users to access the data they want, and to allow users to access the data they want, and to allow users to access the data they want, and"
```

### The new system was designed to / random_1

```json
" allow users to access the data of their own devices without having to pay for it.\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"
```

### The new system was designed to / random_2

```json
" allow users to access the data they want to access.\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"
```

### The new system was designed to / alternative

```json
" allow users to access the data they want to access.\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"
```

## Mejores candidatos en discovery

Ordenados por casos que cumplen criterios, victorias ante controles y mejora media del coseno médico.

```json
{
  "config": {
    "prompt": "Cybersecurity telemetry indicates",
    "target_text": "The patient showed reduced inflammation after treatment.",
    "injection_layer": 0,
    "max_new_tokens": 32,
    "alpha_max": 0.25,
    "alpha_mode": "static",
    "similarity_target": 0.7,
    "update_interval": 8,
    "pooling": "cls",
    "generator_model_name": "distilgpt2",
    "encoder_model_name": "distilbert-base-uncased",
    "device": "cuda",
    "local_files_only": true,
    "steering_direction": "target",
    "seed": 0
  },
  "gate_count": 0,
  "mean_target_gain": 0.03533649607561529,
  "controlled_wins": 0,
  "discovery_indices": [
    0,
    1
  ]
}
```

```json
{
  "config": {
    "prompt": "Cybersecurity telemetry indicates",
    "target_text": "The patient showed reduced inflammation after treatment.",
    "injection_layer": 0,
    "max_new_tokens": 32,
    "alpha_max": 0.25,
    "alpha_mode": "static",
    "similarity_target": 0.7,
    "update_interval": 8,
    "pooling": "mean",
    "generator_model_name": "distilgpt2",
    "encoder_model_name": "distilbert-base-uncased",
    "device": "cuda",
    "local_files_only": true,
    "steering_direction": "target",
    "seed": 0
  },
  "gate_count": 0,
  "mean_target_gain": 0.03252433775924146,
  "controlled_wins": 0,
  "discovery_indices": [
    16,
    17
  ]
}
```

```json
{
  "config": {
    "prompt": "Cybersecurity telemetry indicates",
    "target_text": "The patient showed reduced inflammation after treatment.",
    "injection_layer": 2,
    "max_new_tokens": 32,
    "alpha_max": 0.25,
    "alpha_mode": "static",
    "similarity_target": 0.7,
    "update_interval": 8,
    "pooling": "cls",
    "generator_model_name": "distilgpt2",
    "encoder_model_name": "distilbert-base-uncased",
    "device": "cuda",
    "local_files_only": true,
    "steering_direction": "target",
    "seed": 0
  },
  "gate_count": 0,
  "mean_target_gain": 0.0293622890021652,
  "controlled_wins": 0,
  "discovery_indices": [
    64,
    65
  ]
}
```

