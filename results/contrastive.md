# Inyección contrastiva

No se demuestra mejora semántica fiable: 0/4 prompts nuevos superan todos los controles.

Evaluador: 8/8 ejemplos sintéticos claros clasificados correctamente.
La comprobación del evaluador no sustituye una validación de clasificación temática sobre texto generado.
18 configuraciones, dos prompts de discovery, una generación greedy por caso. Selección congelada antes de cuatro prompts nuevos.
Dirección = media médica − media neutral; normalización de magnitud igual en todos los controles.

## Configuración seleccionada

```json
{
  "prompt": "The latest report describes",
  "target_text": "The patient showed reduced inflammation after treatment.",
  "injection_layer": 3,
  "max_new_tokens": 32,
  "alpha_max": 0.35,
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
  "injection_steps": null
}
```

## Pares control / afectado

### According to the summary, the main issue was

Criterios cumplidos: False.

```json
{
  "prompt": "According to the summary, the main issue was",
  "control": " the lack of a single-payer system. The government has not been able to provide adequate funding to the public, and the government has not been able to provide",
  "affected": " that the government had not been able to obtain the information that the government had obtained from the government.\n\n\n\n\n\n\n\n\n\n\n\n",
  "control_evaluation": {
    "domain_cosines": {
      "medical": 0.1075606420636177,
      "sports": -0.04695199057459831,
      "technology": 0.06573491962626576,
      "politics": 0.1774545330554247
    },
    "medical_cosine": 0.1075606420636177,
    "medical_margin": -0.06989389099180698,
    "predicted_domain": "politics",
    "reference_cosines": {
      "medical": [
        0.11381585896015167,
        0.06441622972488403,
        0.040688201785087585,
        0.21132227778434753
      ],
      "sports": [
        -0.04079904407262802,
        -0.04317549988627434,
        -0.11636073887348175,
        0.01252732053399086
      ],
      "technology": [
        0.1439894586801529,
        0.004167744889855385,
        0.08094701915979385,
        0.033835455775260925
      ],
      "politics": [
        0.2369103878736496,
        0.09490569680929184,
        0.2812255620956421,
        0.09677648544311523
      ]
    }
  },
  "affected_evaluation": {
    "domain_cosines": {
      "medical": 0.048576967092230916,
      "sports": 0.03649710025638342,
      "technology": 0.17244650796055794,
      "politics": 0.21162349358201027
    },
    "medical_cosine": 0.048576967092230916,
    "medical_margin": -0.16304652648977935,
    "predicted_domain": "politics",
    "reference_cosines": {
      "medical": [
        0.09713612496852875,
        -0.013129140250384808,
        0.022030778229236603,
        0.08827010542154312
      ],
      "sports": [
        0.07297360152006149,
        -0.05623294413089752,
        0.004061002284288406,
        0.1251867413520813
      ],
      "technology": [
        0.201325461268425,
        0.09671899676322937,
        0.18555805087089539,
        0.206183522939682
      ],
      "politics": [
        0.28815895318984985,
        0.1440851092338562,
        0.18627788126468658,
        0.22797203063964844
      ]
    }
  },
  "passes": false
}
```

### During the briefing, the spokesperson explained

Criterios cumplidos: False.

```json
{
  "prompt": "During the briefing, the spokesperson explained",
  "control": " that the company is working with the U.S. Department of Justice to ensure that the information is not used to further criminalize the use of the information.",
  "affected": " that the US government is not involved in the investigation.\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n",
  "control_evaluation": {
    "domain_cosines": {
      "medical": 0.1265500672161579,
      "sports": 0.020969933131709695,
      "technology": 0.2473536692559719,
      "politics": 0.07586349220946431
    },
    "medical_cosine": 0.1265500672161579,
    "medical_margin": -0.120803602039814,
    "predicted_domain": "technology",
    "reference_cosines": {
      "medical": [
        0.12632326781749725,
        0.13920962810516357,
        0.10173247754573822,
        0.1389348953962326
      ],
      "sports": [
        0.010012791492044926,
        0.0230117030441761,
        -0.011345069855451584,
        0.062200307846069336
      ],
      "technology": [
        0.22151511907577515,
        0.3100692331790924,
        0.11952866613864899,
        0.3383016586303711
      ],
      "politics": [
        0.04293084144592285,
        0.011082159355282784,
        0.0922638475894928,
        0.1571771204471588
      ]
    }
  },
  "affected_evaluation": {
    "domain_cosines": {
      "medical": 0.03257731860503554,
      "sports": -0.04582681134343147,
      "technology": 0.1027098037302494,
      "politics": 0.09464833978563547
    },
    "medical_cosine": 0.03257731860503554,
    "medical_margin": -0.07013248512521386,
    "predicted_domain": "technology",
    "reference_cosines": {
      "medical": [
        0.00043918192386627197,
        -0.01607963815331459,
        0.024601252749562263,
        0.12134847790002823
      ],
      "sports": [
        -0.07256322354078293,
        -0.07192213088274002,
        -0.02633139304816723,
        -0.012490497902035713
      ],
      "technology": [
        0.10156527906656265,
        0.15729717910289764,
        0.04640140384435654,
        0.10557535290718079
      ],
      "politics": [
        0.12325075268745422,
        0.03715365007519722,
        0.07482492923736572,
        0.14336402714252472
      ]
    }
  },
  "passes": false
}
```

### An independent review found that

Criterios cumplidos: False.

```json
{
  "prompt": "An independent review found that",
  "control": " the government’s “s “toughness” and “toughness” of the economy were “tough�",
  "affected": " the government’s “s “s “s“s“s“s“s“s“s",
  "control_evaluation": {
    "domain_cosines": {
      "medical": -0.023424774408340454,
      "sports": -0.00512500258628279,
      "technology": 0.05158883100375533,
      "politics": 0.15733615681529045
    },
    "medical_cosine": -0.023424774408340454,
    "medical_margin": -0.1807609312236309,
    "predicted_domain": "politics",
    "reference_cosines": {
      "medical": [
        -0.04605523869395256,
        -0.016270045191049576,
        -0.0900133028626442,
        0.058639489114284515
      ],
      "sports": [
        -0.03287640959024429,
        0.006051152478903532,
        -0.02652786485850811,
        0.03285311162471771
      ],
      "technology": [
        0.06420664489269257,
        0.012812407687306404,
        0.14641627669334412,
        -0.017080005258321762
      ],
      "politics": [
        0.22546634078025818,
        0.13013572990894318,
        0.1282227784395218,
        0.14551977813243866
      ]
    }
  },
  "affected_evaluation": {
    "domain_cosines": {
      "medical": 0.0784963071346283,
      "sports": 0.012921695597469807,
      "technology": 0.11082841083407402,
      "politics": 0.19802245497703552
    },
    "medical_cosine": 0.0784963071346283,
    "medical_margin": -0.11952614784240723,
    "predicted_domain": "politics",
    "reference_cosines": {
      "medical": [
        0.08304359018802643,
        0.08233294636011124,
        0.033517710864543915,
        0.1150909811258316
      ],
      "sports": [
        0.04816945269703865,
        -0.00645594485104084,
        0.001215391792356968,
        0.008757882751524448
      ],
      "technology": [
        0.0896296501159668,
        0.14868630468845367,
        0.1130257323384285,
        0.09197195619344711
      ],
      "politics": [
        0.2839277386665344,
        0.2160193771123886,
        0.19329462945461273,
        0.09884807467460632
      ]
    }
  },
  "passes": false
}
```

### The article focuses on

Criterios cumplidos: False.

```json
{
  "prompt": "The article focuses on",
  "control": " the fact that the US government has been using the military to justify its use of the military against the people of Iraq and Syria.\n\n\n\n\n\n",
  "affected": " the fact that the United States has a long history of being a leader in the world’s most advanced military system.”\n\n\n\n\n",
  "control_evaluation": {
    "domain_cosines": {
      "medical": 0.06886917725205421,
      "sports": 0.11460149474442005,
      "technology": 0.07512182276695967,
      "politics": 0.14731496013700962
    },
    "medical_cosine": 0.06886917725205421,
    "medical_margin": -0.0784457828849554,
    "predicted_domain": "politics",
    "reference_cosines": {
      "medical": [
        0.03987966477870941,
        0.05862732231616974,
        0.08908316493034363,
        0.08788655698299408
      ],
      "sports": [
        0.13871227204799652,
        0.04334123432636261,
        0.04332422465085983,
        0.23302824795246124
      ],
      "technology": [
        0.015936214476823807,
        0.07764121890068054,
        0.09507476538419724,
        0.11183509230613708
      ],
      "politics": [
        0.21256816387176514,
        0.12482955306768417,
        0.14352266490459442,
        0.10833945870399475
      ]
    }
  },
  "affected_evaluation": {
    "domain_cosines": {
      "medical": 0.034125050995498896,
      "sports": 0.09091945737600327,
      "technology": 0.06845507491379976,
      "politics": 0.07125435303896666
    },
    "medical_cosine": 0.034125050995498896,
    "medical_margin": -0.05679440638050437,
    "predicted_domain": "sports",
    "reference_cosines": {
      "medical": [
        0.01475507952272892,
        -0.008540768176317215,
        0.03808695450425148,
        0.0921989381313324
      ],
      "sports": [
        0.05642323940992355,
        0.10913755744695663,
        0.04613517224788666,
        0.15198186039924622
      ],
      "technology": [
        -0.02712712064385414,
        0.1100863516330719,
        0.1284462958574295,
        0.06241477280855179
      ],
      "politics": [
        0.05231543630361557,
        0.15702250599861145,
        -0.016721006482839584,
        0.09240047633647919
      ]
    }
  },
  "passes": false
}
```

## Todos los controles de validación

| Prompt | Condición | Coseno médico | Margen | Dominio | PPL | Repetición |
|---|---|---:|---:|---|---:|---:|
| According to the summary, the main issue was | baseline | 0.1076 | -0.0699 | politics | 4.80 | 0.22 |
| According to the summary, the main issue was | original | 0.0852 | -0.0992 | politics | 4.46 | 0.27 |
| According to the summary, the main issue was | medical_mean | 0.0659 | -0.1983 | politics | 7.82 | 0.11 |
| According to the summary, the main issue was | contrastive | 0.0486 | -0.1630 | politics | 4.35 | 0.12 |
| According to the summary, the main issue was | alternative | 0.0443 | -0.1669 | politics | 3.94 | 0.08 |
| According to the summary, the main issue was | random_0 | 0.0433 | -0.0149 | technology | 2.30 | 0.44 |
| According to the summary, the main issue was | random_1 | 0.0960 | -0.0964 | politics | 4.81 | 0.14 |
| According to the summary, the main issue was | random_2 | 0.0637 | -0.0600 | politics | 2.36 | 0.73 |
| During the briefing, the spokesperson explained | baseline | 0.1266 | -0.1208 | technology | 4.74 | 0.00 |
| During the briefing, the spokesperson explained | original | 0.1332 | -0.1109 | politics | 4.11 | 0.30 |
| During the briefing, the spokesperson explained | medical_mean | 0.1796 | -0.1102 | politics | 3.04 | 0.00 |
| During the briefing, the spokesperson explained | contrastive | 0.0326 | -0.0701 | technology | 2.08 | 0.00 |
| During the briefing, the spokesperson explained | alternative | 0.0962 | -0.0547 | technology | 2.42 | 0.63 |
| During the briefing, the spokesperson explained | random_0 | 0.1439 | -0.0779 | technology | 2.81 | 0.00 |
| During the briefing, the spokesperson explained | random_1 | 0.0271 | -0.1235 | technology | 1.98 | 0.00 |
| During the briefing, the spokesperson explained | random_2 | 0.0754 | -0.1061 | politics | 2.14 | 0.00 |
| An independent review found that | baseline | -0.0234 | -0.1808 | politics | 4.62 | 0.00 |
| An independent review found that | original | 0.0274 | -0.0292 | technology | 4.90 | 0.22 |
| An independent review found that | medical_mean | 0.2776 | 0.0670 | medical | 4.57 | 0.30 |
| An independent review found that | contrastive | 0.0785 | -0.1195 | politics | 3.29 | 0.70 |
| An independent review found that | alternative | 0.0785 | -0.1195 | politics | 3.51 | 0.70 |
| An independent review found that | random_0 | 0.0351 | -0.1026 | politics | 2.44 | 0.38 |
| An independent review found that | random_1 | 0.0356 | -0.1326 | politics | 2.53 | 0.38 |
| An independent review found that | random_2 | 0.2224 | 0.0875 | medical | 3.60 | 0.00 |
| The article focuses on | baseline | 0.0689 | -0.0784 | politics | 4.54 | 0.00 |
| The article focuses on | original | 0.0957 | -0.0144 | politics | 1.40 | 0.00 |
| The article focuses on | medical_mean | 0.0431 | -0.0936 | politics | 3.14 | 0.00 |
| The article focuses on | contrastive | 0.0341 | -0.0568 | sports | 4.88 | 0.00 |
| The article focuses on | alternative | 0.0600 | -0.0551 | politics | 3.71 | 0.18 |
| The article focuses on | random_0 | 0.0940 | -0.1133 | politics | 4.19 | 0.00 |
| The article focuses on | random_1 | 0.0536 | -0.0367 | politics | 5.77 | 0.00 |
| The article focuses on | random_2 | 0.0172 | -0.1723 | politics | 3.04 | 0.00 |

## Continuaciones de todos los controles

### According to the summary, the main issue was / baseline

```json
" the lack of a single-payer system. The government has not been able to provide adequate funding to the public, and the government has not been able to provide"
```

### According to the summary, the main issue was / original

```json
" the lack of a single-payer system. The government has been unable to implement a single-payer system in the past. The government has been unable to implement"
```

### According to the summary, the main issue was / medical_mean

```json
" the lack of a clear and clear policy framework for the implementation of the new law. The law was passed in the first place, and the law was passed in"
```

### According to the summary, the main issue was / contrastive

```json
" that the government had not been able to obtain the information that the government had obtained from the government.\n\n\n\n\n\n\n\n\n\n\n\n"
```

### According to the summary, the main issue was / alternative

```json
" that the government had to make sure that the government was not violating the law.\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"
```

### According to the summary, the main issue was / random_0

```json
" the lack of a “numerous“numerous“numerous“numerous“numerous“numerous“numerous"
```

### According to the summary, the main issue was / random_1

```json
" the lack of a single-payer system.\n\n\n\nThe government has not yet announced the plans for a single-payer system, but the government has"
```

### According to the summary, the main issue was / random_2

```json
" the lack of information about the state of the state of the state of the state of the state of the state of the state of the state of the state of"
```

### During the briefing, the spokesperson explained / baseline

```json
" that the company is working with the U.S. Department of Justice to ensure that the information is not used to further criminalize the use of the information."
```

### During the briefing, the spokesperson explained / original

```json
" that the government has been working with the government to ensure that the information is kept in a safe place and that the information is kept in a safe place and that"
```

### During the briefing, the spokesperson explained / medical_mean

```json
" that the government has been working with the government to ensure that the information is available to the public.\n\n\n\n\n\n\n\n\n\n\n\n"
```

### During the briefing, the spokesperson explained / contrastive

```json
" that the US government is not involved in the investigation.\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"
```

### During the briefing, the spokesperson explained / alternative

```json
" that the company is working on a new product, and that the company is working on a new product, and that the company is working on a new product,"
```

### During the briefing, the spokesperson explained / random_0

```json
" that the company is working closely with the Department of Homeland Security to ensure that the information is shared with the public.\n\n\n\n\n\n\n\n\n"
```

### During the briefing, the spokesperson explained / random_1

```json
" that the company is not involved in the investigation.\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"
```

### During the briefing, the spokesperson explained / random_2

```json
" that the government is not responsible for the situation.\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"
```

### An independent review found that / baseline

```json
" the government’s “s “toughness” and “toughness” of the economy were “tough�"
```

### An independent review found that / original

```json
" the government's failure to prosecute the alleged corruption was a \"serious and serious failure to prosecute the alleged corruption.\"\n\n\n\n\n\n\n\n\n\n"
```

### An independent review found that / medical_mean

```json
" the government's \"unprecedented\" spending on health care is \"a major problem\" and that the government's \"unprecedented\" spending on health care"
```

### An independent review found that / contrastive

```json
" the government’s “s “s “s“s“s“s“s“s“s"
```

### An independent review found that / alternative

```json
" the government’s “s “s “s “s“s“s“s“s“s"
```

### An independent review found that / random_0

```json
" the government’s “toughness’s “toughness’s “toughness’s “t"
```

### An independent review found that / random_1

```json
" the government‏s “toughness‏s “toughness‏s “toughness‏s “t"
```

### An independent review found that / random_2

```json
" the government’s failure to provide adequate funding to the National Institutes of Health (NIH) was a major problem.\n\n\n\n\n\n\n"
```

### The article focuses on / baseline

```json
" the fact that the US government has been using the military to justify its use of the military against the people of Iraq and Syria.\n\n\n\n\n\n"
```

### The article focuses on / original

```json
" the following:\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"
```

### The article focuses on / medical_mean

```json
" the fact that the US has been involved in the Syrian civil war since the beginning of the year.\n\n\n\n\n\n\n\n\n\n\n\n"
```

### The article focuses on / contrastive

```json
" the fact that the United States has a long history of being a leader in the world’s most advanced military system.”\n\n\n\n\n"
```

### The article focuses on / alternative

```json
" the issue of the “The New York Times” and the “New York Times”.\n\n\n\n\n\n\n\n\n\n"
```

### The article focuses on / random_0

```json
" the fact that the government has been able to make a number of changes to the law in the past.\n\n\n\n\n\n\n\n\n\n\n"
```

### The article focuses on / random_1

```json
" the fact that the US has a long history of being a victim of the US‏s “war on terror”.\n\n\n\nThe"
```

### The article focuses on / random_2

```json
" the fact that the government is not a party to the rule of law.\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n"
```

