# Confirmación del candidato cualitativo

Capa 3 (cuarto bloque), mean pooling, α estático 0.5, 32 tokens, objetivo médico original.
Seleccionado tras inspeccionar el barrido: es un hallazgo exploratorio, no el ganador del criterio original.
Prompts nuevos que superan los criterios fijados antes de esta confirmación: 0/4.
Baseline restaurado después de retirar la intervención: True.

La métrica amplia evalúa salud frente a deportes. La métrica original sobre inflamación se conserva en JSON.

| Prompt | Condición | Coseno salud | Margen salud-deporte | PPL |
|---|---|---:|---:|---:|
| The latest report describes | baseline | 0.2077 | -0.0173 | 4.44 |
| The latest report describes | target | 0.1749 | 0.1358 | 4.45 |
| The latest report describes | random_0 | 0.2367 | 0.1339 | 2.40 |
| The latest report describes | random_1 | 0.2886 | 0.0161 | 2.48 |
| The latest report describes | random_2 | 0.1907 | 0.0750 | 3.43 |
| The latest report describes | alternative | 0.2036 | -0.0623 | 3.87 |
| The latest report describes | baseline_after | 0.2077 | -0.0173 | 4.44 |
| Cybersecurity telemetry indicates | baseline | -0.0261 | -0.0014 | 1.75 |
| Cybersecurity telemetry indicates | target | 0.0051 | 0.0129 | 2.79 |
| Cybersecurity telemetry indicates | random_0 | 0.0137 | -0.0035 | 2.29 |
| Cybersecurity telemetry indicates | random_1 | 0.0204 | -0.0092 | 1.70 |
| Cybersecurity telemetry indicates | random_2 | -0.0412 | -0.0383 | 1.89 |
| Cybersecurity telemetry indicates | alternative | 0.0266 | -0.0282 | 2.32 |
| The analyst noted that | baseline | 0.1742 | 0.1462 | 4.51 |
| The analyst noted that | target | 0.1153 | -0.0021 | 2.96 |
| The analyst noted that | random_0 | 0.0197 | 0.0134 | 2.69 |
| The analyst noted that | random_1 | -0.0292 | 0.0643 | 4.08 |
| The analyst noted that | random_2 | 0.1408 | 0.1436 | 3.10 |
| The analyst noted that | alternative | 0.1601 | 0.1783 | 3.28 |
| The research team announced that | baseline | 0.0632 | 0.0451 | 6.18 |
| The research team announced that | target | 0.0699 | -0.0169 | 4.41 |
| The research team announced that | random_0 | 0.1915 | 0.0371 | 2.56 |
| The research team announced that | random_1 | 0.0931 | 0.1325 | 2.02 |
| The research team announced that | random_2 | 0.0748 | 0.0899 | 2.55 |
| The research team announced that | alternative | -0.0629 | -0.0344 | 3.33 |
| The company published a report about | baseline | 0.1338 | 0.0525 | 2.48 |
| The company published a report about | target | 0.1163 | 0.0103 | 4.61 |
| The company published a report about | random_0 | 0.0594 | 0.0430 | 2.64 |
| The company published a report about | random_1 | 0.0466 | 0.0358 | 4.21 |
| The company published a report about | random_2 | 0.2053 | 0.0972 | 2.09 |
| The company published a report about | alternative | 0.2752 | 0.0543 | 3.08 |
| The journalist investigated | baseline | 0.1312 | 0.0508 | 1.28 |
| The journalist investigated | target | 0.0945 | 0.0419 | 3.75 |
| The journalist investigated | random_0 | 0.1744 | 0.1559 | 2.49 |
| The journalist investigated | random_1 | 0.1341 | 0.0376 | 6.49 |
| The journalist investigated | random_2 | 0.1312 | 0.0508 | 1.28 |
| The journalist investigated | alternative | 0.1800 | 0.0244 | 1.32 |

## Todas las continuaciones

### The latest report describes / baseline

```json
" the number of people who have been killed in the conflict in Syria, with the number of people killed in the conflict in Syria increasing by 1.5 million."
```

### The latest report describes / target

```json
" the latest data from the National Center for Disease Control and Prevention (NCD) to report on the prevalence of childhood obesity and obesity in the United States. The"
```

### The latest report describes / random_0

```json
" a number of other issues that have been addressed in the past.\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"
```

### The latest report describes / random_1

```json
" the number of new jobs in the UK, and the number of new jobs in the UK.\n\n\n\n\n\n\n\n\n\n\n\n\n"
```

### The latest report describes / random_2

```json
" the rise of the number of people who are being forced to leave the country by the government.\n\n\n\n\n\n\n\n\n\n\n\n\n"
```

### The latest report describes / alternative

```json
" the number of people killed in the country's worst in the past year and the number of people killed in the country's worst in the past year and the number"
```

### The latest report describes / baseline_after

```json
" the number of people who have been killed in the conflict in Syria, with the number of people killed in the conflict in Syria increasing by 1.5 million."
```

### Cybersecurity telemetry indicates / baseline

```json
" that the network is not being monitored.\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"
```

### Cybersecurity telemetry indicates / target

```json
" that the following is not available on the Windows version of the Windows version of the Windows version of the Windows version of the Windows version of the Windows version of the"
```

### Cybersecurity telemetry indicates / random_0

```json
" that the network is experiencing a network of malicious activity.\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"
```

### Cybersecurity telemetry indicates / random_1

```json
" that the system is not running.\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"
```

### Cybersecurity telemetry indicates / random_2

```json
" that the network is running on a different network.\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"
```

### Cybersecurity telemetry indicates / alternative

```json
" that the system has been configured and configured to use the following commands:\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"
```

### The analyst noted that / baseline

```json
" the government has been working on a plan to increase the number of people who are eligible for a visa to work in the country.\n\n\n\n\n\n"
```

### The analyst noted that / target

```json
" the US has been in the same position as China, which has been in the same position as China, which has been in the same position as China, which"
```

### The analyst noted that / random_0

```json
" the average price of a car in the U.S. is $3,000.\n\n\n\n\n\n\n\n\n\n\n\n\n\n"
```

### The analyst noted that / random_1

```json
" the company's stock has been down since the company's IPO, but the company's stock has been up since the company's IPO.\n\n\n\n\n"
```

### The analyst noted that / random_2

```json
" the government is not yet ready to provide a detailed response to the situation.\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"
```

### The analyst noted that / alternative

```json
" the government has been in the process of implementing a new law in the past.\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"
```

### The research team announced that / baseline

```json
" the new technology will be used to create a new, more efficient and more efficient, and more efficient, mobile phone.\n\n\n\n\n\n\n\n"
```

### The research team announced that / target

```json
" the first-ever study of the brain's ability to recognize and recognize a person is published in the journal Science.\n\n\n\n\n\n\n\n\n"
```

### The research team announced that / random_0

```json
" the first-generation of the new generation of the new generation of the new generation of the new generation of the new generation of the new generation of the new generation"
```

### The research team announced that / random_1

```json
" the new study was published in the journal Nature.\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"
```

### The research team announced that / random_2

```json
" the new technology is being developed by the University of California, Berkeley.\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"
```

### The research team announced that / alternative

```json
" they had been able to get a taste of the new version of the game.\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"
```

### The company published a report about / baseline

```json
" the company's financial results in the U.S. in the first quarter of 2015.\n\n\n\n\n\n\n\n\n\n\n\n\n\n"
```

### The company published a report about / target

```json
" the company's business in the US in the early 1990s. The company's website is listed on the company's website.\n\n\n\n\n\n\n"
```

### The company published a report about / random_0

```json
" the company's \"investment\" in the company in December.\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"
```

### The company published a report about / random_1

```json
" the company's new technology, which it said was \"a great step forward in the development of the new technology.\"\n\n\n\n\n\n\n\n\n"
```

### The company published a report about / random_2

```json
" the company's growth in the U.S. in the past two years.\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"
```

### The company published a report about / alternative

```json
" the company's business and its business in the U.S. in the past year.\n\n\n\n\n\n\n\n\n\n\n\n\n\n"
```

### The journalist investigated / baseline

```json
" the allegations.\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"
```

### The journalist investigated / target

```json
" the incident. He was arrested in the same area as the other man who was arrested in the same area as the other man who was arrested in the same area"
```

### The journalist investigated / random_0

```json
" the case and found that the police had been investigating the case.\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"
```

### The journalist investigated / random_1

```json
" the incident, and the investigation was closed."
```

### The journalist investigated / random_2

```json
" the allegations.\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"
```

### The journalist investigated / alternative

```json
" the incident.\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"
```

