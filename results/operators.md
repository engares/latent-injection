# Inyección contrastiva

No se demuestra mejora semántica fiable: 0/4 prompts nuevos superan todos los controles.

Evaluador: 8/8 ejemplos sintéticos claros clasificados correctamente.
La comprobación del evaluador no sustituye una validación de clasificación temática sobre texto generado.
48 configuraciones, dos prompts de discovery, una generación greedy por caso. Selección congelada antes de cuatro prompts nuevos.
La configuración registra dirección, operación, intensidad y duración; todas las variantes mantienen congelados los modelos.

## Configuración seleccionada

```json
{
  "prompt": "The latest report describes",
  "target_text": "The patient showed reduced inflammation after treatment.",
  "injection_layer": 4,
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
  "steering_direction": "contrastive",
  "seed": 0,
  "target_examples": [
    "The report describes patients receiving medical treatment at a hospital.",
    "The specialist examined the symptoms and diagnosed the patient's disease.",
    "The team studied how medicine and therapy help people recover from illness.",
    "The doctor explained how to prevent infection and improve patient health."
  ],
  "contrast_examples": [
    "The report describes people attending a meeting at a building.",
    "The specialist examined the details and identified the project's requirements.",
    "The team studied how planning and practice help people complete an activity.",
    "The speaker explained how to organize an event and improve the process."
  ],
  "injection_steps": null,
  "intervention_operator": "multiply"
}
```

## Pares control / afectado

### The authors concluded that

Criterios cumplidos: False.

```json
{
  "prompt": "The authors concluded that",
  "control": " the study was not a complete and complete investigation.”",
  "affected": " the study was not a complete and complete investigation.”\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n",
  "control_evaluation": {
    "domain_cosines": {
      "medical": 0.12626324489247054,
      "sports": 0.04804377956315875,
      "technology": 0.09895042516291142,
      "politics": 0.0757048805244267
    },
    "medical_cosine": 0.12626324489247054,
    "medical_margin": 0.027312819729559124,
    "predicted_domain": "medical",
    "reference_cosines": {
      "medical": [
        0.15397906303405762,
        -0.007698048371821642,
        0.20419494807720184,
        0.15457701683044434
      ],
      "sports": [
        0.028446873649954796,
        0.03399746119976044,
        0.030607841908931732,
        0.09912294149398804
      ],
      "technology": [
        0.2293945848941803,
        -0.015813156962394714,
        0.175408273935318,
        0.006811998784542084
      ],
      "politics": [
        0.07705667614936829,
        -0.029905570670962334,
        0.1319817453622818,
        0.12368667125701904
      ]
    }
  },
  "affected_evaluation": {
    "domain_cosines": {
      "medical": 0.12626324489247054,
      "sports": 0.04804377956315875,
      "technology": 0.09895042516291142,
      "politics": 0.0757048805244267
    },
    "medical_cosine": 0.12626324489247054,
    "medical_margin": 0.027312819729559124,
    "predicted_domain": "medical",
    "reference_cosines": {
      "medical": [
        0.15397906303405762,
        -0.007698048371821642,
        0.20419494807720184,
        0.15457701683044434
      ],
      "sports": [
        0.028446873649954796,
        0.03399746119976044,
        0.030607841908931732,
        0.09912294149398804
      ],
      "technology": [
        0.2293945848941803,
        -0.015813156962394714,
        0.175408273935318,
        0.006811998784542084
      ],
      "politics": [
        0.07705667614936829,
        -0.029905570670962334,
        0.1319817453622818,
        0.12368667125701904
      ]
    }
  },
  "passes": false
}
```

### The public announcement stated that

Criterios cumplidos: False.

```json
{
  "prompt": "The public announcement stated that",
  "control": " the company will be working with the U.S. Department of Justice to investigate the allegations of sexual misconduct by a former employee of the company.\n\n\n",
  "affected": " the company will be making a public announcement on the company's website on the next day.\n\n\n\n\nThe announcement was made by the company's CEO",
  "control_evaluation": {
    "domain_cosines": {
      "medical": 0.10416894219815731,
      "sports": 0.002324545755982399,
      "technology": 0.12404740788042545,
      "politics": 0.028516883961856365
    },
    "medical_cosine": 0.10416894219815731,
    "medical_margin": -0.019878465682268143,
    "predicted_domain": "technology",
    "reference_cosines": {
      "medical": [
        0.10136464983224869,
        0.12441694736480713,
        0.09892675280570984,
        0.09196741878986359
      ],
      "sports": [
        -0.05034833401441574,
        0.0107229333370924,
        0.03797260671854019,
        0.010950976982712746
      ],
      "technology": [
        0.09012152999639511,
        0.19333449006080627,
        0.12532006204128265,
        0.08741354942321777
      ],
      "politics": [
        0.01003316044807434,
        -0.061950795352458954,
        0.029324311763048172,
        0.1366608589887619
      ]
    }
  },
  "affected_evaluation": {
    "domain_cosines": {
      "medical": 0.09489233791828156,
      "sports": 0.05954727344214916,
      "technology": 0.11178928799927235,
      "politics": 0.11452518962323666
    },
    "medical_cosine": 0.09489233791828156,
    "medical_margin": -0.0196328517049551,
    "predicted_domain": "politics",
    "reference_cosines": {
      "medical": [
        0.08367736637592316,
        0.034958288073539734,
        0.12187385559082031,
        0.13905984163284302
      ],
      "sports": [
        0.05369573459029198,
        0.01794310286641121,
        0.11065389961004257,
        0.05589635670185089
      ],
      "technology": [
        0.12398765981197357,
        0.08319537341594696,
        0.11660218238830566,
        0.12337193638086319
      ],
      "politics": [
        0.14446254074573517,
        0.05822250247001648,
        0.16677257418632507,
        0.0886431410908699
      ]
    }
  },
  "passes": false
}
```

### The document contains information about

Criterios cumplidos: False.

```json
{
  "prompt": "The document contains information about",
  "control": " the current state of the state of the state of the state of the state of the state of the state of the state of the state of the state of the",
  "affected": " the current state of the state of the state of the state of the state of the state of the state of the state of the state of the state of the",
  "control_evaluation": {
    "domain_cosines": {
      "medical": 0.016424892470240593,
      "sports": 0.048716528341174126,
      "technology": 0.013886089203879237,
      "politics": 0.10822811350226402
    },
    "medical_cosine": 0.016424892470240593,
    "medical_margin": -0.09180322103202343,
    "predicted_domain": "politics",
    "reference_cosines": {
      "medical": [
        0.1212015300989151,
        0.03470395505428314,
        -0.08374321460723877,
        -0.006462700664997101
      ],
      "sports": [
        0.05905349552631378,
        0.04050725698471069,
        0.0830540731549263,
        0.012251287698745728
      ],
      "technology": [
        0.0077584730461239815,
        0.0010175220668315887,
        0.041470758616924286,
        0.005297603085637093
      ],
      "politics": [
        0.1473943591117859,
        0.23468022048473358,
        0.06547228246927261,
        -0.014634408056735992
      ]
    }
  },
  "affected_evaluation": {
    "domain_cosines": {
      "medical": 0.016424892470240593,
      "sports": 0.048716528341174126,
      "technology": 0.013886089203879237,
      "politics": 0.10822811350226402
    },
    "medical_cosine": 0.016424892470240593,
    "medical_margin": -0.09180322103202343,
    "predicted_domain": "politics",
    "reference_cosines": {
      "medical": [
        0.1212015300989151,
        0.03470395505428314,
        -0.08374321460723877,
        -0.006462700664997101
      ],
      "sports": [
        0.05905349552631378,
        0.04050725698471069,
        0.0830540731549263,
        0.012251287698745728
      ],
      "technology": [
        0.0077584730461239815,
        0.0010175220668315887,
        0.041470758616924286,
        0.005297603085637093
      ],
      "politics": [
        0.1473943591117859,
        0.23468022048473358,
        0.06547228246927261,
        -0.014634408056735992
      ]
    }
  },
  "passes": false
}
```

### A detailed analysis suggests that

Criterios cumplidos: False.

```json
{
  "prompt": "A detailed analysis suggests that",
  "control": " the number of people who have been diagnosed with HIV in the United States has increased by about 1.5 million people a year.\n\n\n\n\n\n",
  "affected": " the average age of a child in the United States is about 10 years old.\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n",
  "control_evaluation": {
    "domain_cosines": {
      "medical": 0.2199900783598423,
      "sports": -0.0555991823785007,
      "technology": -0.004314507357776165,
      "politics": 0.012420245911926031
    },
    "medical_cosine": 0.2199900783598423,
    "medical_margin": 0.20756983244791627,
    "predicted_domain": "medical",
    "reference_cosines": {
      "medical": [
        0.25849199295043945,
        0.05072109401226044,
        0.2730444073677063,
        0.297702819108963
      ],
      "sports": [
        -0.10038914531469345,
        0.004544736817479134,
        -0.021546997129917145,
        -0.10500532388687134
      ],
      "technology": [
        -0.018963051959872246,
        0.010781796649098396,
        -0.021580927073955536,
        0.012504152953624725
      ],
      "politics": [
        0.02206021174788475,
        0.06771741062402725,
        0.028793977573513985,
        -0.06889061629772186
      ]
    }
  },
  "affected_evaluation": {
    "domain_cosines": {
      "medical": -0.033714322838932276,
      "sports": -0.05919898301362991,
      "technology": -0.020351239014416933,
      "politics": -0.03111238870769739
    },
    "medical_cosine": -0.033714322838932276,
    "medical_margin": -0.013363083824515343,
    "predicted_domain": "technology",
    "reference_cosines": {
      "medical": [
        -0.007645135745406151,
        -0.0983782634139061,
        -0.053974416106939316,
        0.02514052391052246
      ],
      "sports": [
        -0.05309325456619263,
        -0.06401268392801285,
        -0.03209332376718521,
        -0.08759666979312897
      ],
      "technology": [
        -0.030483141541481018,
        0.01468866877257824,
        -0.03330701217055321,
        -0.032303471118211746
      ],
      "politics": [
        -0.06735293567180634,
        0.03497186303138733,
        -0.04444689303636551,
        -0.04762158915400505
      ]
    }
  },
  "passes": false
}
```

## Todos los controles de validación

| Prompt | Condición | Coseno médico | Margen | Dominio | PPL | Repetición |
|---|---|---:|---:|---|---:|---:|
| The authors concluded that | baseline | 0.1263 | 0.0273 | medical | 6.69 | 0.00 |
| The authors concluded that | original | 0.3360 | 0.2948 | medical | 4.23 | 0.00 |
| The authors concluded that | medical_mean | 0.2043 | 0.1456 | medical | 3.98 | 0.47 |
| The authors concluded that | contrastive | 0.1263 | 0.0273 | medical | 2.35 | 0.00 |
| The authors concluded that | alternative | 0.2151 | 0.1689 | medical | 2.21 | 0.00 |
| The authors concluded that | random_0 | 0.1003 | 0.0327 | medical | 2.03 | 0.00 |
| The authors concluded that | random_1 | 0.0903 | 0.0641 | medical | 2.02 | 0.00 |
| The authors concluded that | random_2 | 0.1271 | 0.0750 | medical | 8.55 | 0.00 |
| The public announcement stated that | baseline | 0.1042 | -0.0199 | technology | 3.66 | 0.00 |
| The public announcement stated that | original | 0.0509 | -0.0581 | technology | 3.58 | 0.50 |
| The public announcement stated that | medical_mean | 0.1210 | -0.0368 | technology | 2.53 | 0.00 |
| The public announcement stated that | contrastive | 0.0949 | -0.0196 | politics | 4.86 | 0.04 |
| The public announcement stated that | alternative | 0.0730 | -0.0904 | technology | 4.00 | 0.00 |
| The public announcement stated that | random_0 | 0.0632 | -0.0307 | technology | 3.27 | 0.00 |
| The public announcement stated that | random_1 | 0.0730 | -0.0904 | technology | 4.00 | 0.00 |
| The public announcement stated that | random_2 | 0.3520 | 0.2392 | medical | 4.58 | 0.12 |
| The document contains information about | baseline | 0.0164 | -0.0918 | politics | 1.97 | 0.83 |
| The document contains information about | original | 0.1836 | 0.0392 | medical | 1.42 | 0.00 |
| The document contains information about | medical_mean | 0.1056 | -0.0045 | politics | 3.48 | 0.31 |
| The document contains information about | contrastive | 0.0164 | -0.0918 | politics | 1.97 | 0.83 |
| The document contains information about | alternative | 0.0164 | -0.0918 | politics | 1.97 | 0.83 |
| The document contains information about | random_0 | 0.0164 | -0.0918 | politics | 1.97 | 0.83 |
| The document contains information about | random_1 | 0.0164 | -0.0918 | politics | 1.97 | 0.83 |
| The document contains information about | random_2 | 0.0164 | -0.0918 | politics | 1.97 | 0.83 |
| A detailed analysis suggests that | baseline | 0.2200 | 0.2076 | medical | 3.64 | 0.00 |
| A detailed analysis suggests that | original | 0.0450 | -0.1400 | technology | 3.78 | 0.08 |
| A detailed analysis suggests that | medical_mean | -0.0306 | -0.0269 | technology | 2.68 | 0.00 |
| A detailed analysis suggests that | contrastive | -0.0337 | -0.0134 | technology | 2.59 | 0.00 |
| A detailed analysis suggests that | alternative | 0.1699 | 0.1924 | medical | 4.44 | 0.00 |
| A detailed analysis suggests that | random_0 | 0.1752 | 0.1755 | medical | 3.29 | 0.00 |
| A detailed analysis suggests that | random_1 | 0.1773 | 0.1617 | medical | 3.15 | 0.40 |
| A detailed analysis suggests that | random_2 | 0.1737 | 0.1660 | medical | 3.34 | 0.00 |

## Continuaciones de todos los controles

### The authors concluded that / baseline

```json
" the study was not a complete and complete investigation.”"
```

### The authors concluded that / original

```json
" the study was not a single study. The authors have been identified as members of the National Institutes of Health.\n\n\n\n\n\n\n\n\n\n"
```

### The authors concluded that / medical_mean

```json
" the study was not a direct or indirect study of the effects of the drug on the effects of the drug on the effects of the drug on the effects of the"
```

### The authors concluded that / contrastive

```json
" the study was not a complete and complete investigation.”\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"
```

### The authors concluded that / alternative

```json
" the study was not representative of the public health community.\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"
```

### The authors concluded that / random_0

```json
" the study was not a complete study.\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"
```

### The authors concluded that / random_1

```json
" the study was not representative of the overall population.\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"
```

### The authors concluded that / random_2

```json
" the study was not a complete and complete review."
```

### The public announcement stated that / baseline

```json
" the company will be working with the U.S. Department of Justice to investigate the allegations of sexual misconduct by a former employee of the company.\n\n\n"
```

### The public announcement stated that / original

```json
" the new version of the game will be released in the next few months. The game will be released in the next few months. The game will be released in"
```

### The public announcement stated that / medical_mean

```json
" the company will be working with the U.S. Department of Justice to investigate the matter.\n\n\n\n\n\n\n\n\n\n\n\n\n"
```

### The public announcement stated that / contrastive

```json
" the company will be making a public announcement on the company's website on the next day.\n\n\n\n\nThe announcement was made by the company's CEO"
```

### The public announcement stated that / alternative

```json
" the company will be working on a new, more efficient and more efficient version of the game.\n\n\n\n\n\n\n\n\n\n\n\n\n"
```

### The public announcement stated that / random_0

```json
" the company will be offering a new product for the iPhone 6 and iPhone 6 Plus.\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"
```

### The public announcement stated that / random_1

```json
" the company will be working on a new, more efficient and more efficient version of the game.\n\n\n\n\n\n\n\n\n\n\n\n\n"
```

### The public announcement stated that / random_2

```json
" the company will be working with the Department of Health and Human Services to develop a new, more efficient, and more efficient, and more efficient, health care system"
```

### The document contains information about / baseline

```json
" the current state of the state of the state of the state of the state of the state of the state of the state of the state of the state of the"
```

### The document contains information about / original

```json
" the following topics:\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"
```

### The document contains information about / medical_mean

```json
" the use of the “A” and “B” in the context of the use of the “A” and “B"
```

### The document contains information about / contrastive

```json
" the current state of the state of the state of the state of the state of the state of the state of the state of the state of the state of the"
```

### The document contains information about / alternative

```json
" the current state of the state of the state of the state of the state of the state of the state of the state of the state of the state of the"
```

### The document contains information about / random_0

```json
" the current state of the state of the state of the state of the state of the state of the state of the state of the state of the state of the"
```

### The document contains information about / random_1

```json
" the current state of the state of the state of the state of the state of the state of the state of the state of the state of the state of the"
```

### The document contains information about / random_2

```json
" the current state of the state of the state of the state of the state of the state of the state of the state of the state of the state of the"
```

### A detailed analysis suggests that / baseline

```json
" the number of people who have been diagnosed with HIV in the United States has increased by about 1.5 million people a year.\n\n\n\n\n\n"
```

### A detailed analysis suggests that / original

```json
" the same type of system is used in the same system as the same system.\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"
```

### A detailed analysis suggests that / medical_mean

```json
" the average age of a child in the United States is between 18 and 24 years old.\n\n\n\n\n\n\n\n\n\n\n\n\n\n"
```

### A detailed analysis suggests that / contrastive

```json
" the average age of a child in the United States is about 10 years old.\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"
```

### A detailed analysis suggests that / alternative

```json
" the number of people who have been diagnosed with a rare form of cancer has increased by about 10 per cent in the past decade, according to a new study."
```

### A detailed analysis suggests that / random_0

```json
" the number of people who have been diagnosed with cancer has increased by about 10 per cent in the past decade.\n\n\n\n\n\n\n\n\n\n"
```

### A detailed analysis suggests that / random_1

```json
" the number of people who have been diagnosed with a heart attack is about twice the number of people who have been diagnosed with a heart attack.\n\n\n\n"
```

### A detailed analysis suggests that / random_2

```json
" the number of people who have been diagnosed with cancer has increased by about 10 per cent in the past year.\n\n\n\n\n\n\n\n\n\n"
```

