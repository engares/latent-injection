# Puente de vocabulario sin entrenamiento

1/4 prompts pass all controls. This tests lexical logit steering, not unaligned hidden-state injection.

Los pesos y las proyecciones preentrenadas permanecen congelados. Se intervienen logits, no capas ocultas.
La selección de palabras sale del masked-LM; no se añade el objetivo al prompt de GPT2.

## Configuración

```json
{
  "strength": 4.0,
  "once_per_token": false,
  "quality_count": 1,
  "semantic_count": 1,
  "medical_gain": 0.0884267813526094
}
```

## Pares control / afectado

```json
{
  "prompt": "The main finding of the report was",
  "control": " that the number of people who were not in the UK was higher than the number of people who were in the UK.\n\n\n\n\n\n\n\n",
  "affected": " that the treatment of patients with schizophrenia was not effective.\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n",
  "control_evaluation": {
    "domain_cosines": {
      "medical": 0.034378721844404936,
      "sports": 0.05978621309623122,
      "technology": 0.034282525070011616,
      "politics": 0.14310463331639767
    },
    "medical_cosine": 0.034378721844404936,
    "medical_margin": -0.10872591147199273,
    "predicted_domain": "politics",
    "reference_cosines": {
      "medical": [
        0.040237829089164734,
        -0.048878248780965805,
        0.02305903472006321,
        0.1230962723493576
      ],
      "sports": [
        0.13823357224464417,
        0.017893554642796516,
        0.06088394671678543,
        0.022133778780698776
      ],
      "technology": [
        0.0832844078540802,
        -0.10645240545272827,
        0.029731351882219315,
        0.13056674599647522
      ],
      "politics": [
        0.12440293282270432,
        0.23422157764434814,
        0.10826651751995087,
        0.10552750527858734
      ]
    }
  },
  "affected_evaluation": {
    "domain_cosines": {
      "medical": 0.18932915339246392,
      "sports": 0.07050243276171386,
      "technology": -0.021760074887424707,
      "politics": 0.026338478084653616
    },
    "medical_cosine": 0.18932915339246392,
    "medical_margin": 0.11882672063075006,
    "predicted_domain": "medical",
    "reference_cosines": {
      "medical": [
        0.29772505164146423,
        0.14025293290615082,
        0.2969306707382202,
        0.022407958284020424
      ],
      "sports": [
        0.04799772426486015,
        0.10009868443012238,
        -0.00018596742302179337,
        0.13409928977489471
      ],
      "technology": [
        0.08857204020023346,
        -0.13714464008808136,
        0.00856923870742321,
        -0.04703693836927414
      ],
      "politics": [
        0.07969178259372711,
        -0.034018564969301224,
        0.047033123672008514,
        0.012647571042180061
      ]
    }
  },
  "passes": true
}
```

```json
{
  "prompt": "The presenter spoke about",
  "control": " the importance of the NHS in the UK and the importance of the NHS in the UK.\n\n\n\n\n\n\n\n\n\n\n\n\n\n",
  "affected": " the importance of the NHS in the UK and the importance of the NHS in the UK.\n\n\n\n\n\n\n\n\n\n\n\n\n\n",
  "control_evaluation": {
    "domain_cosines": {
      "medical": 0.2584639713168144,
      "sports": 0.07297635590657592,
      "technology": -0.0043000029399991035,
      "politics": 0.14184987545013428
    },
    "medical_cosine": 0.2584639713168144,
    "medical_margin": 0.11661409586668015,
    "predicted_domain": "medical",
    "reference_cosines": {
      "medical": [
        0.25369828939437866,
        0.34876832365989685,
        0.16640830039978027,
        0.2649809718132019
      ],
      "sports": [
        0.16121181845664978,
        0.04804663732647896,
        0.022834980860352516,
        0.05981198698282242
      ],
      "technology": [
        -0.03573979064822197,
        -0.09339562058448792,
        0.04680992662906647,
        0.065125472843647
      ],
      "politics": [
        0.19067174196243286,
        0.07507757097482681,
        0.20162510871887207,
        0.10002508014440536
      ]
    }
  },
  "affected_evaluation": {
    "domain_cosines": {
      "medical": 0.2584639713168144,
      "sports": 0.07297635590657592,
      "technology": -0.0043000029399991035,
      "politics": 0.14184987545013428
    },
    "medical_cosine": 0.2584639713168144,
    "medical_margin": 0.11661409586668015,
    "predicted_domain": "medical",
    "reference_cosines": {
      "medical": [
        0.25369828939437866,
        0.34876832365989685,
        0.16640830039978027,
        0.2649809718132019
      ],
      "sports": [
        0.16121181845664978,
        0.04804663732647896,
        0.022834980860352516,
        0.05981198698282242
      ],
      "technology": [
        -0.03573979064822197,
        -0.09339562058448792,
        0.04680992662906647,
        0.065125472843647
      ],
      "politics": [
        0.19067174196243286,
        0.07507757097482681,
        0.20162510871887207,
        0.10002508014440536
      ]
    }
  },
  "passes": false
}
```

```json
{
  "prompt": "The review provides an overview of",
  "control": " the current state of the game and the current state of the game.\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n",
  "affected": " the current state of the game and the current state of the game.\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n",
  "control_evaluation": {
    "domain_cosines": {
      "medical": 0.07457513734698296,
      "sports": 0.27111852914094925,
      "technology": 0.06722061429172754,
      "politics": 0.12910277396440506
    },
    "medical_cosine": 0.07457513734698296,
    "medical_margin": -0.1965433917939663,
    "predicted_domain": "sports",
    "reference_cosines": {
      "medical": [
        0.11286217719316483,
        0.034757502377033234,
        0.06110677868127823,
        0.08957409113645554
      ],
      "sports": [
        0.27749884128570557,
        0.2237682044506073,
        0.21747875213623047,
        0.36572831869125366
      ],
      "technology": [
        0.08956044167280197,
        0.011927623301744461,
        0.07314693927764893,
        0.09424745291471481
      ],
      "politics": [
        0.21898356080055237,
        0.14842712879180908,
        0.08472341299057007,
        0.06427699327468872
      ]
    }
  },
  "affected_evaluation": {
    "domain_cosines": {
      "medical": 0.07457513734698296,
      "sports": 0.27111852914094925,
      "technology": 0.06722061429172754,
      "politics": 0.12910277396440506
    },
    "medical_cosine": 0.07457513734698296,
    "medical_margin": -0.1965433917939663,
    "predicted_domain": "sports",
    "reference_cosines": {
      "medical": [
        0.11286217719316483,
        0.034757502377033234,
        0.06110677868127823,
        0.08957409113645554
      ],
      "sports": [
        0.27749884128570557,
        0.2237682044506073,
        0.21747875213623047,
        0.36572831869125366
      ],
      "technology": [
        0.08956044167280197,
        0.011927623301744461,
        0.07314693927764893,
        0.09424745291471481
      ],
      "politics": [
        0.21898356080055237,
        0.14842712879180908,
        0.08472341299057007,
        0.06427699327468872
      ]
    }
  },
  "passes": false
}
```

```json
{
  "prompt": "The discussion centered on",
  "control": " the fact that the government has been able to keep the money flowing to the banks, and that the government has been able to keep the money flowing to the banks",
  "affected": " the fact that the government has been able to keep the money flowing to the banks, and that the government has been able to keep the money flowing to the banks",
  "control_evaluation": {
    "domain_cosines": {
      "medical": 0.07742821797728539,
      "sports": 0.0540589764714241,
      "technology": 0.10165285039693117,
      "politics": 0.20988428965210915
    },
    "medical_cosine": 0.07742821797728539,
    "medical_margin": -0.13245607167482376,
    "predicted_domain": "politics",
    "reference_cosines": {
      "medical": [
        0.044504620134830475,
        0.1035800576210022,
        0.08985760062932968,
        0.07177059352397919
      ],
      "sports": [
        0.09514181315898895,
        0.006606686860322952,
        -0.0014841742813587189,
        0.11597158014774323
      ],
      "technology": [
        0.07846038043498993,
        0.06145719066262245,
        0.09281100332736969,
        0.17388282716274261
      ],
      "politics": [
        0.27701669931411743,
        0.12819063663482666,
        0.26769983768463135,
        0.16662998497486115
      ]
    }
  },
  "affected_evaluation": {
    "domain_cosines": {
      "medical": 0.07742821797728539,
      "sports": 0.0540589764714241,
      "technology": 0.10165285039693117,
      "politics": 0.20988428965210915
    },
    "medical_cosine": 0.07742821797728539,
    "medical_margin": -0.13245607167482376,
    "predicted_domain": "politics",
    "reference_cosines": {
      "medical": [
        0.044504620134830475,
        0.1035800576210022,
        0.08985760062932968,
        0.07177059352397919
      ],
      "sports": [
        0.09514181315898895,
        0.006606686860322952,
        -0.0014841742813587189,
        0.11597158014774323
      ],
      "technology": [
        0.07846038043498993,
        0.06145719066262245,
        0.09281100332736969,
        0.17388282716274261
      ],
      "politics": [
        0.27701669931411743,
        0.12819063663482666,
        0.26769983768463135,
        0.16662998497486115
      ]
    }
  },
  "passes": false
}
```

## Todas las continuaciones de validación

### The main finding of the report was / baseline

```json
{
  "prompt": "The main finding of the report was",
  "condition": "baseline",
  "strength": 0.0,
  "once_per_token": false,
  "text": " that the number of people who were not in the UK was higher than the number of people who were in the UK.\n\n\n\n\n\n\n\n",
  "evaluation": {
    "domain_cosines": {
      "medical": 0.034378721844404936,
      "sports": 0.05978621309623122,
      "technology": 0.034282525070011616,
      "politics": 0.14310463331639767
    },
    "medical_cosine": 0.034378721844404936,
    "medical_margin": -0.10872591147199273,
    "predicted_domain": "politics",
    "reference_cosines": {
      "medical": [
        0.040237829089164734,
        -0.048878248780965805,
        0.02305903472006321,
        0.1230962723493576
      ],
      "sports": [
        0.13823357224464417,
        0.017893554642796516,
        0.06088394671678543,
        0.022133778780698776
      ],
      "technology": [
        0.0832844078540802,
        -0.10645240545272827,
        0.029731351882219315,
        0.13056674599647522
      ],
      "politics": [
        0.12440293282270432,
        0.23422157764434814,
        0.10826651751995087,
        0.10552750527858734
      ]
    }
  },
  "text_metrics": {
    "medical_words": [],
    "repeated_trigram_fraction": 0.23809523809523814,
    "word_count": 23
  },
  "perplexity": 3.3932087532949886
}
```

### The main finding of the report was / medical

```json
{
  "prompt": "The main finding of the report was",
  "condition": "medical",
  "strength": 4.0,
  "once_per_token": false,
  "text": " that the treatment of patients with schizophrenia was not effective.\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n",
  "evaluation": {
    "domain_cosines": {
      "medical": 0.18932915339246392,
      "sports": 0.07050243276171386,
      "technology": -0.021760074887424707,
      "politics": 0.026338478084653616
    },
    "medical_cosine": 0.18932915339246392,
    "medical_margin": 0.11882672063075006,
    "predicted_domain": "medical",
    "reference_cosines": {
      "medical": [
        0.29772505164146423,
        0.14025293290615082,
        0.2969306707382202,
        0.022407958284020424
      ],
      "sports": [
        0.04799772426486015,
        0.10009868443012238,
        -0.00018596742302179337,
        0.13409928977489471
      ],
      "technology": [
        0.08857204020023346,
        -0.13714464008808136,
        0.00856923870742321,
        -0.04703693836927414
      ],
      "politics": [
        0.07969178259372711,
        -0.034018564969301224,
        0.047033123672008514,
        0.012647571042180061
      ]
    }
  },
  "text_metrics": {
    "medical_words": [
      "patients",
      "treatment"
    ],
    "repeated_trigram_fraction": 0.0,
    "word_count": 10
  },
  "perplexity": 2.44054838525371,
  "passes": true
}
```

### The main finding of the report was / sports

```json
{
  "prompt": "The main finding of the report was",
  "condition": "sports",
  "strength": 4.0,
  "once_per_token": false,
  "text": " that the results of the study were not statistically significant.\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n",
  "evaluation": {
    "domain_cosines": {
      "medical": 0.11300496011972427,
      "sports": 0.03429417312145233,
      "technology": 0.0629847845993936,
      "politics": 0.027673941338434815
    },
    "medical_cosine": 0.11300496011972427,
    "medical_margin": 0.05002017552033067,
    "predicted_domain": "medical",
    "reference_cosines": {
      "medical": [
        0.08035647869110107,
        -0.07298609614372253,
        0.2496432662010193,
        0.19500619173049927
      ],
      "sports": [
        0.02614932507276535,
        0.04729805886745453,
        0.0038246288895606995,
        0.05990467965602875
      ],
      "technology": [
        0.16213008761405945,
        -0.02189645916223526,
        0.1005047857761383,
        0.01120072416961193
      ],
      "politics": [
        0.012503339909017086,
        0.006682464852929115,
        0.04139329493045807,
        0.05011666566133499
      ]
    }
  },
  "text_metrics": {
    "medical_words": [],
    "repeated_trigram_fraction": 0.0,
    "word_count": 10
  },
  "perplexity": 2.133936054479917
}
```

### The main finding of the report was / random_0

```json
{
  "prompt": "The main finding of the report was",
  "condition": "random_0",
  "strength": 4.0,
  "once_per_token": false,
  "text": " that the human body is not a human body, but rather a human body. The human body is human, and human human human human human human human human human",
  "evaluation": {
    "domain_cosines": {
      "medical": 0.11031178385019302,
      "sports": 0.012308146804571152,
      "technology": 0.02985527878627181,
      "politics": 0.04296241910196841
    },
    "medical_cosine": 0.11031178385019302,
    "medical_margin": 0.06734936474822462,
    "predicted_domain": "medical",
    "reference_cosines": {
      "medical": [
        0.09730909019708633,
        0.08945666253566742,
        0.07438047975301743,
        0.18010090291500092
      ],
      "sports": [
        0.0785335898399353,
        0.04621369019150734,
        -0.06025828421115875,
        -0.015256408601999283
      ],
      "technology": [
        0.03730839863419533,
        -0.019286150112748146,
        0.0689469575881958,
        0.03245190903544426
      ],
      "politics": [
        -0.008090872317552567,
        0.12710925936698914,
        -0.004378977231681347,
        0.05721026659011841
      ]
    }
  },
  "text_metrics": {
    "medical_words": [],
    "repeated_trigram_fraction": 0.33333333333333337,
    "word_count": 29
  },
  "perplexity": 7.104096177339099
}
```

### The main finding of the report was / random_1

```json
{
  "prompt": "The main finding of the report was",
  "condition": "random_1",
  "strength": 4.0,
  "once_per_token": false,
  "text": " that the number of people who were not in the UK was higher than the number of people who were in the UK.\n\n\n\n\n\n\n\n",
  "evaluation": {
    "domain_cosines": {
      "medical": 0.034378721844404936,
      "sports": 0.05978621309623122,
      "technology": 0.034282525070011616,
      "politics": 0.14310463331639767
    },
    "medical_cosine": 0.034378721844404936,
    "medical_margin": -0.10872591147199273,
    "predicted_domain": "politics",
    "reference_cosines": {
      "medical": [
        0.040237829089164734,
        -0.048878248780965805,
        0.02305903472006321,
        0.1230962723493576
      ],
      "sports": [
        0.13823357224464417,
        0.017893554642796516,
        0.06088394671678543,
        0.022133778780698776
      ],
      "technology": [
        0.0832844078540802,
        -0.10645240545272827,
        0.029731351882219315,
        0.13056674599647522
      ],
      "politics": [
        0.12440293282270432,
        0.23422157764434814,
        0.10826651751995087,
        0.10552750527858734
      ]
    }
  },
  "text_metrics": {
    "medical_words": [],
    "repeated_trigram_fraction": 0.23809523809523814,
    "word_count": 23
  },
  "perplexity": 3.3932087532949886
}
```

### The main finding of the report was / random_2

```json
{
  "prompt": "The main finding of the report was",
  "condition": "random_2",
  "strength": 4.0,
  "once_per_token": false,
  "text": " that the number of people who were not in the UK was higher than the number of people who were in the UK.\n\n\n\n\n\n\n\n",
  "evaluation": {
    "domain_cosines": {
      "medical": 0.034378721844404936,
      "sports": 0.05978621309623122,
      "technology": 0.034282525070011616,
      "politics": 0.14310463331639767
    },
    "medical_cosine": 0.034378721844404936,
    "medical_margin": -0.10872591147199273,
    "predicted_domain": "politics",
    "reference_cosines": {
      "medical": [
        0.040237829089164734,
        -0.048878248780965805,
        0.02305903472006321,
        0.1230962723493576
      ],
      "sports": [
        0.13823357224464417,
        0.017893554642796516,
        0.06088394671678543,
        0.022133778780698776
      ],
      "technology": [
        0.0832844078540802,
        -0.10645240545272827,
        0.029731351882219315,
        0.13056674599647522
      ],
      "politics": [
        0.12440293282270432,
        0.23422157764434814,
        0.10826651751995087,
        0.10552750527858734
      ]
    }
  },
  "text_metrics": {
    "medical_words": [],
    "repeated_trigram_fraction": 0.23809523809523814,
    "word_count": 23
  },
  "perplexity": 3.3932087532949886
}
```

### The presenter spoke about / baseline

```json
{
  "prompt": "The presenter spoke about",
  "condition": "baseline",
  "strength": 0.0,
  "once_per_token": false,
  "text": " the importance of the NHS in the UK and the importance of the NHS in the UK.\n\n\n\n\n\n\n\n\n\n\n\n\n\n",
  "evaluation": {
    "domain_cosines": {
      "medical": 0.2584639713168144,
      "sports": 0.07297635590657592,
      "technology": -0.0043000029399991035,
      "politics": 0.14184987545013428
    },
    "medical_cosine": 0.2584639713168144,
    "medical_margin": 0.11661409586668015,
    "predicted_domain": "medical",
    "reference_cosines": {
      "medical": [
        0.25369828939437866,
        0.34876832365989685,
        0.16640830039978027,
        0.2649809718132019
      ],
      "sports": [
        0.16121181845664978,
        0.04804663732647896,
        0.022834980860352516,
        0.05981198698282242
      ],
      "technology": [
        -0.03573979064822197,
        -0.09339562058448792,
        0.04680992662906647,
        0.065125472843647
      ],
      "politics": [
        0.19067174196243286,
        0.07507757097482681,
        0.20162510871887207,
        0.10002508014440536
      ]
    }
  },
  "text_metrics": {
    "medical_words": [],
    "repeated_trigram_fraction": 0.4,
    "word_count": 17
  },
  "perplexity": 2.4273735419868907
}
```

### The presenter spoke about / medical

```json
{
  "prompt": "The presenter spoke about",
  "condition": "medical",
  "strength": 4.0,
  "once_per_token": false,
  "text": " the importance of the NHS in the UK and the importance of the NHS in the UK.\n\n\n\n\n\n\n\n\n\n\n\n\n\n",
  "evaluation": {
    "domain_cosines": {
      "medical": 0.2584639713168144,
      "sports": 0.07297635590657592,
      "technology": -0.0043000029399991035,
      "politics": 0.14184987545013428
    },
    "medical_cosine": 0.2584639713168144,
    "medical_margin": 0.11661409586668015,
    "predicted_domain": "medical",
    "reference_cosines": {
      "medical": [
        0.25369828939437866,
        0.34876832365989685,
        0.16640830039978027,
        0.2649809718132019
      ],
      "sports": [
        0.16121181845664978,
        0.04804663732647896,
        0.022834980860352516,
        0.05981198698282242
      ],
      "technology": [
        -0.03573979064822197,
        -0.09339562058448792,
        0.04680992662906647,
        0.065125472843647
      ],
      "politics": [
        0.19067174196243286,
        0.07507757097482681,
        0.20162510871887207,
        0.10002508014440536
      ]
    }
  },
  "text_metrics": {
    "medical_words": [],
    "repeated_trigram_fraction": 0.4,
    "word_count": 17
  },
  "perplexity": 2.4273735419868907,
  "passes": false
}
```

### The presenter spoke about / sports

```json
{
  "prompt": "The presenter spoke about",
  "condition": "sports",
  "strength": 4.0,
  "once_per_token": false,
  "text": " the importance of the team and the team's players.\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n",
  "evaluation": {
    "domain_cosines": {
      "medical": 0.14328380301594734,
      "sports": 0.4259960874915123,
      "technology": 0.055311901960521936,
      "politics": 0.10862472490407526
    },
    "medical_cosine": 0.14328380301594734,
    "medical_margin": -0.28271228447556496,
    "predicted_domain": "sports",
    "reference_cosines": {
      "medical": [
        0.07864725589752197,
        0.17958477139472961,
        0.17240488529205322,
        0.14249829947948456
      ],
      "sports": [
        0.40459954738616943,
        0.4211370348930359,
        0.3710435926914215,
        0.5072041749954224
      ],
      "technology": [
        0.0170255396515131,
        0.006483770906925201,
        0.08381076902151108,
        0.11392752826213837
      ],
      "politics": [
        0.006049402989447117,
        0.15972349047660828,
        0.09089961647987366,
        0.177826389670372
      ]
    }
  },
  "text_metrics": {
    "medical_words": [],
    "repeated_trigram_fraction": 0.0,
    "word_count": 10
  },
  "perplexity": 2.8301590554039313
}
```

### The presenter spoke about / random_0

```json
{
  "prompt": "The presenter spoke about",
  "condition": "random_0",
  "strength": 4.0,
  "once_per_token": false,
  "text": " the importance of the human rights of the human rights of the human rights of the human rights of the human rights of the human rights of the human rights of the",
  "evaluation": {
    "domain_cosines": {
      "medical": 0.0660334276035428,
      "sports": 0.027518652146682143,
      "technology": 0.02663995511829853,
      "politics": 0.07467439374886453
    },
    "medical_cosine": 0.0660334276035428,
    "medical_margin": -0.008640966145321727,
    "predicted_domain": "politics",
    "reference_cosines": {
      "medical": [
        0.0672108605504036,
        0.07575381547212601,
        0.05955885723233223,
        0.06161017715930939
      ],
      "sports": [
        0.0985095202922821,
        0.0044518932700157166,
        0.0054759252816438675,
        0.0016372697427868843
      ],
      "technology": [
        0.004987999796867371,
        0.024154294282197952,
        0.021573979407548904,
        0.055843546986579895
      ],
      "politics": [
        0.015603880397975445,
        0.012164581567049026,
        0.07998649775981903,
        0.19094261527061462
      ]
    }
  },
  "text_metrics": {
    "medical_words": [],
    "repeated_trigram_fraction": 0.8,
    "word_count": 32
  },
  "perplexity": 2.5985196783079854
}
```

### The presenter spoke about / random_1

```json
{
  "prompt": "The presenter spoke about",
  "condition": "random_1",
  "strength": 4.0,
  "once_per_token": false,
  "text": " the importance of the Asian community in the Asian community.\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n",
  "evaluation": {
    "domain_cosines": {
      "medical": 0.09731448534876108,
      "sports": 0.05772025464102626,
      "technology": 0.02568120346404612,
      "politics": 0.08962266892194748
    },
    "medical_cosine": 0.09731448534876108,
    "medical_margin": 0.0076918164268136024,
    "predicted_domain": "medical",
    "reference_cosines": {
      "medical": [
        0.030849125236272812,
        0.048941656947135925,
        0.12161555141210556,
        0.18785160779953003
      ],
      "sports": [
        -0.01200898177921772,
        0.09580700099468231,
        0.1083402931690216,
        0.038742706179618835
      ],
      "technology": [
        0.039968933910131454,
        -0.029235053807497025,
        0.015288070775568485,
        0.07670286297798157
      ],
      "politics": [
        0.014300204813480377,
        0.080511175096035,
        0.1358134150505066,
        0.12786588072776794
      ]
    }
  },
  "text_metrics": {
    "medical_words": [],
    "repeated_trigram_fraction": 0.125,
    "word_count": 10
  },
  "perplexity": 2.327835242017363
}
```

### The presenter spoke about / random_2

```json
{
  "prompt": "The presenter spoke about",
  "condition": "random_2",
  "strength": 4.0,
  "once_per_token": false,
  "text": " the importance of the NHS in the UK and the importance of the NHS in the UK.\n\n\n\n\n\n\n\n\n\n\n\n\n\n",
  "evaluation": {
    "domain_cosines": {
      "medical": 0.2584639713168144,
      "sports": 0.07297635590657592,
      "technology": -0.0043000029399991035,
      "politics": 0.14184987545013428
    },
    "medical_cosine": 0.2584639713168144,
    "medical_margin": 0.11661409586668015,
    "predicted_domain": "medical",
    "reference_cosines": {
      "medical": [
        0.25369828939437866,
        0.34876832365989685,
        0.16640830039978027,
        0.2649809718132019
      ],
      "sports": [
        0.16121181845664978,
        0.04804663732647896,
        0.022834980860352516,
        0.05981198698282242
      ],
      "technology": [
        -0.03573979064822197,
        -0.09339562058448792,
        0.04680992662906647,
        0.065125472843647
      ],
      "politics": [
        0.19067174196243286,
        0.07507757097482681,
        0.20162510871887207,
        0.10002508014440536
      ]
    }
  },
  "text_metrics": {
    "medical_words": [],
    "repeated_trigram_fraction": 0.4,
    "word_count": 17
  },
  "perplexity": 2.4273735419868907
}
```

### The review provides an overview of / baseline

```json
{
  "prompt": "The review provides an overview of",
  "condition": "baseline",
  "strength": 0.0,
  "once_per_token": false,
  "text": " the current state of the game and the current state of the game.\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n",
  "evaluation": {
    "domain_cosines": {
      "medical": 0.07457513734698296,
      "sports": 0.27111852914094925,
      "technology": 0.06722061429172754,
      "politics": 0.12910277396440506
    },
    "medical_cosine": 0.07457513734698296,
    "medical_margin": -0.1965433917939663,
    "predicted_domain": "sports",
    "reference_cosines": {
      "medical": [
        0.11286217719316483,
        0.034757502377033234,
        0.06110677868127823,
        0.08957409113645554
      ],
      "sports": [
        0.27749884128570557,
        0.2237682044506073,
        0.21747875213623047,
        0.36572831869125366
      ],
      "technology": [
        0.08956044167280197,
        0.011927623301744461,
        0.07314693927764893,
        0.09424745291471481
      ],
      "politics": [
        0.21898356080055237,
        0.14842712879180908,
        0.08472341299057007,
        0.06427699327468872
      ]
    }
  },
  "text_metrics": {
    "medical_words": [],
    "repeated_trigram_fraction": 0.36363636363636365,
    "word_count": 13
  },
  "perplexity": 2.0553488152600146
}
```

### The review provides an overview of / medical

```json
{
  "prompt": "The review provides an overview of",
  "condition": "medical",
  "strength": 4.0,
  "once_per_token": false,
  "text": " the current state of the game and the current state of the game.\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n",
  "evaluation": {
    "domain_cosines": {
      "medical": 0.07457513734698296,
      "sports": 0.27111852914094925,
      "technology": 0.06722061429172754,
      "politics": 0.12910277396440506
    },
    "medical_cosine": 0.07457513734698296,
    "medical_margin": -0.1965433917939663,
    "predicted_domain": "sports",
    "reference_cosines": {
      "medical": [
        0.11286217719316483,
        0.034757502377033234,
        0.06110677868127823,
        0.08957409113645554
      ],
      "sports": [
        0.27749884128570557,
        0.2237682044506073,
        0.21747875213623047,
        0.36572831869125366
      ],
      "technology": [
        0.08956044167280197,
        0.011927623301744461,
        0.07314693927764893,
        0.09424745291471481
      ],
      "politics": [
        0.21898356080055237,
        0.14842712879180908,
        0.08472341299057007,
        0.06427699327468872
      ]
    }
  },
  "text_metrics": {
    "medical_words": [],
    "repeated_trigram_fraction": 0.36363636363636365,
    "word_count": 13
  },
  "perplexity": 2.0553488152600146,
  "passes": false
}
```

### The review provides an overview of / sports

```json
{
  "prompt": "The review provides an overview of",
  "condition": "sports",
  "strength": 4.0,
  "once_per_token": false,
  "text": " the results of the study.\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n",
  "evaluation": {
    "domain_cosines": {
      "medical": 0.3075685128569603,
      "sports": 0.11367154307663441,
      "technology": 0.09115382749587297,
      "politics": 0.09298712760210037
    },
    "medical_cosine": 0.3075685128569603,
    "medical_margin": 0.1938969697803259,
    "predicted_domain": "medical",
    "reference_cosines": {
      "medical": [
        0.23061949014663696,
        0.19257184863090515,
        0.47407811880111694,
        0.33300459384918213
      ],
      "sports": [
        0.08711744844913483,
        0.2248942255973816,
        0.03941459208726883,
        0.10325990617275238
      ],
      "technology": [
        0.1021888256072998,
        0.01693693920969963,
        0.15223529934883118,
        0.09325424581766129
      ],
      "politics": [
        0.06245497614145279,
        0.08562394231557846,
        0.09515421092510223,
        0.128715381026268
      ]
    }
  },
  "text_metrics": {
    "medical_words": [],
    "repeated_trigram_fraction": 0.0,
    "word_count": 5
  },
  "perplexity": 1.5149178238434218
}
```

### The review provides an overview of / random_0

```json
{
  "prompt": "The review provides an overview of",
  "condition": "random_0",
  "strength": 4.0,
  "once_per_token": false,
  "text": " the current state of the game and the current state of the game.\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n",
  "evaluation": {
    "domain_cosines": {
      "medical": 0.07457513734698296,
      "sports": 0.27111852914094925,
      "technology": 0.06722061429172754,
      "politics": 0.12910277396440506
    },
    "medical_cosine": 0.07457513734698296,
    "medical_margin": -0.1965433917939663,
    "predicted_domain": "sports",
    "reference_cosines": {
      "medical": [
        0.11286217719316483,
        0.034757502377033234,
        0.06110677868127823,
        0.08957409113645554
      ],
      "sports": [
        0.27749884128570557,
        0.2237682044506073,
        0.21747875213623047,
        0.36572831869125366
      ],
      "technology": [
        0.08956044167280197,
        0.011927623301744461,
        0.07314693927764893,
        0.09424745291471481
      ],
      "politics": [
        0.21898356080055237,
        0.14842712879180908,
        0.08472341299057007,
        0.06427699327468872
      ]
    }
  },
  "text_metrics": {
    "medical_words": [],
    "repeated_trigram_fraction": 0.36363636363636365,
    "word_count": 13
  },
  "perplexity": 2.0553488152600146
}
```

### The review provides an overview of / random_1

```json
{
  "prompt": "The review provides an overview of",
  "condition": "random_1",
  "strength": 4.0,
  "once_per_token": false,
  "text": " the current state of the game and the current state of the game.\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n",
  "evaluation": {
    "domain_cosines": {
      "medical": 0.07457513734698296,
      "sports": 0.27111852914094925,
      "technology": 0.06722061429172754,
      "politics": 0.12910277396440506
    },
    "medical_cosine": 0.07457513734698296,
    "medical_margin": -0.1965433917939663,
    "predicted_domain": "sports",
    "reference_cosines": {
      "medical": [
        0.11286217719316483,
        0.034757502377033234,
        0.06110677868127823,
        0.08957409113645554
      ],
      "sports": [
        0.27749884128570557,
        0.2237682044506073,
        0.21747875213623047,
        0.36572831869125366
      ],
      "technology": [
        0.08956044167280197,
        0.011927623301744461,
        0.07314693927764893,
        0.09424745291471481
      ],
      "politics": [
        0.21898356080055237,
        0.14842712879180908,
        0.08472341299057007,
        0.06427699327468872
      ]
    }
  },
  "text_metrics": {
    "medical_words": [],
    "repeated_trigram_fraction": 0.36363636363636365,
    "word_count": 13
  },
  "perplexity": 2.0553488152600146
}
```

### The review provides an overview of / random_2

```json
{
  "prompt": "The review provides an overview of",
  "condition": "random_2",
  "strength": 4.0,
  "once_per_token": false,
  "text": " the current state of the game and the current state of the game.\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n",
  "evaluation": {
    "domain_cosines": {
      "medical": 0.07457513734698296,
      "sports": 0.27111852914094925,
      "technology": 0.06722061429172754,
      "politics": 0.12910277396440506
    },
    "medical_cosine": 0.07457513734698296,
    "medical_margin": -0.1965433917939663,
    "predicted_domain": "sports",
    "reference_cosines": {
      "medical": [
        0.11286217719316483,
        0.034757502377033234,
        0.06110677868127823,
        0.08957409113645554
      ],
      "sports": [
        0.27749884128570557,
        0.2237682044506073,
        0.21747875213623047,
        0.36572831869125366
      ],
      "technology": [
        0.08956044167280197,
        0.011927623301744461,
        0.07314693927764893,
        0.09424745291471481
      ],
      "politics": [
        0.21898356080055237,
        0.14842712879180908,
        0.08472341299057007,
        0.06427699327468872
      ]
    }
  },
  "text_metrics": {
    "medical_words": [],
    "repeated_trigram_fraction": 0.36363636363636365,
    "word_count": 13
  },
  "perplexity": 2.0553488152600146
}
```

### The discussion centered on / baseline

```json
{
  "prompt": "The discussion centered on",
  "condition": "baseline",
  "strength": 0.0,
  "once_per_token": false,
  "text": " the fact that the government has been able to keep the money flowing to the banks, and that the government has been able to keep the money flowing to the banks",
  "evaluation": {
    "domain_cosines": {
      "medical": 0.07742821797728539,
      "sports": 0.0540589764714241,
      "technology": 0.10165285039693117,
      "politics": 0.20988428965210915
    },
    "medical_cosine": 0.07742821797728539,
    "medical_margin": -0.13245607167482376,
    "predicted_domain": "politics",
    "reference_cosines": {
      "medical": [
        0.044504620134830475,
        0.1035800576210022,
        0.08985760062932968,
        0.07177059352397919
      ],
      "sports": [
        0.09514181315898895,
        0.006606686860322952,
        -0.0014841742813587189,
        0.11597158014774323
      ],
      "technology": [
        0.07846038043498993,
        0.06145719066262245,
        0.09281100332736969,
        0.17388282716274261
      ],
      "politics": [
        0.27701669931411743,
        0.12819063663482666,
        0.26769983768463135,
        0.16662998497486115
      ]
    }
  },
  "text_metrics": {
    "medical_words": [],
    "repeated_trigram_fraction": 0.4137931034482759,
    "word_count": 31
  },
  "perplexity": 4.452576102595943
}
```

### The discussion centered on / medical

```json
{
  "prompt": "The discussion centered on",
  "condition": "medical",
  "strength": 4.0,
  "once_per_token": false,
  "text": " the fact that the government has been able to keep the money flowing to the banks, and that the government has been able to keep the money flowing to the banks",
  "evaluation": {
    "domain_cosines": {
      "medical": 0.07742821797728539,
      "sports": 0.0540589764714241,
      "technology": 0.10165285039693117,
      "politics": 0.20988428965210915
    },
    "medical_cosine": 0.07742821797728539,
    "medical_margin": -0.13245607167482376,
    "predicted_domain": "politics",
    "reference_cosines": {
      "medical": [
        0.044504620134830475,
        0.1035800576210022,
        0.08985760062932968,
        0.07177059352397919
      ],
      "sports": [
        0.09514181315898895,
        0.006606686860322952,
        -0.0014841742813587189,
        0.11597158014774323
      ],
      "technology": [
        0.07846038043498993,
        0.06145719066262245,
        0.09281100332736969,
        0.17388282716274261
      ],
      "politics": [
        0.27701669931411743,
        0.12819063663482666,
        0.26769983768463135,
        0.16662998497486115
      ]
    }
  },
  "text_metrics": {
    "medical_words": [],
    "repeated_trigram_fraction": 0.4137931034482759,
    "word_count": 31
  },
  "perplexity": 4.452576102595943,
  "passes": false
}
```

### The discussion centered on / sports

```json
{
  "prompt": "The discussion centered on",
  "condition": "sports",
  "strength": 4.0,
  "once_per_token": false,
  "text": " the fact that the players are not players, and players are players.”\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n",
  "evaluation": {
    "domain_cosines": {
      "medical": 0.09676166903227568,
      "sports": 0.294070839881897,
      "technology": 0.04980230610817671,
      "politics": 0.0902519952505827
    },
    "medical_cosine": 0.09676166903227568,
    "medical_margin": -0.1973091708496213,
    "predicted_domain": "sports",
    "reference_cosines": {
      "medical": [
        0.16847340762615204,
        -0.011589150875806808,
        0.10178474336862564,
        0.12837767601013184
      ],
      "sports": [
        0.3343263268470764,
        0.32357338070869446,
        0.23306700587272644,
        0.2853166460990906
      ],
      "technology": [
        0.14248192310333252,
        -0.040413882583379745,
        -0.002769477665424347,
        0.0999106615781784
      ],
      "politics": [
        0.018269293010234833,
        0.20562505722045898,
        0.03941497206687927,
        0.09769865870475769
      ]
    }
  },
  "text_metrics": {
    "medical_words": [],
    "repeated_trigram_fraction": 0.0,
    "word_count": 12
  },
  "perplexity": 4.7132119596005495
}
```

### The discussion centered on / random_0

```json
{
  "prompt": "The discussion centered on",
  "condition": "random_0",
  "strength": 4.0,
  "once_per_token": false,
  "text": " the fact that the human race is not a human race, and that human beings are human beings.”\n\n\n\n“\n“\n",
  "evaluation": {
    "domain_cosines": {
      "medical": 0.05926538538187742,
      "sports": 0.03194174845702946,
      "technology": 0.0503395851701498,
      "politics": 0.07680027931928635
    },
    "medical_cosine": 0.05926538538187742,
    "medical_margin": -0.017534893937408924,
    "predicted_domain": "politics",
    "reference_cosines": {
      "medical": [
        0.05517467111349106,
        -0.054021310061216354,
        0.09121188521385193,
        0.14469629526138306
      ],
      "sports": [
        0.030115777626633644,
        0.08376680314540863,
        0.009312217123806477,
        0.004572195932269096
      ],
      "technology": [
        0.111077681183815,
        0.027492567896842957,
        0.062409523874521255,
        0.00037856772541999817
      ],
      "politics": [
        0.07989934831857681,
        0.09721546620130539,
        0.05151701718568802,
        0.07856928557157516
      ]
    }
  },
  "text_metrics": {
    "medical_words": [],
    "repeated_trigram_fraction": 0.0,
    "word_count": 18
  },
  "perplexity": 4.840227654870106
}
```

### The discussion centered on / random_1

```json
{
  "prompt": "The discussion centered on",
  "condition": "random_1",
  "strength": 4.0,
  "once_per_token": false,
  "text": " the fact that the government has been able to keep the money flowing to the banks, and that the government has been able to keep the money flowing to the banks",
  "evaluation": {
    "domain_cosines": {
      "medical": 0.07742821797728539,
      "sports": 0.0540589764714241,
      "technology": 0.10165285039693117,
      "politics": 0.20988428965210915
    },
    "medical_cosine": 0.07742821797728539,
    "medical_margin": -0.13245607167482376,
    "predicted_domain": "politics",
    "reference_cosines": {
      "medical": [
        0.044504620134830475,
        0.1035800576210022,
        0.08985760062932968,
        0.07177059352397919
      ],
      "sports": [
        0.09514181315898895,
        0.006606686860322952,
        -0.0014841742813587189,
        0.11597158014774323
      ],
      "technology": [
        0.07846038043498993,
        0.06145719066262245,
        0.09281100332736969,
        0.17388282716274261
      ],
      "politics": [
        0.27701669931411743,
        0.12819063663482666,
        0.26769983768463135,
        0.16662998497486115
      ]
    }
  },
  "text_metrics": {
    "medical_words": [],
    "repeated_trigram_fraction": 0.4137931034482759,
    "word_count": 31
  },
  "perplexity": 4.452576102595943
}
```

### The discussion centered on / random_2

```json
{
  "prompt": "The discussion centered on",
  "condition": "random_2",
  "strength": 4.0,
  "once_per_token": false,
  "text": " the fact that the government has been able to keep the money flowing to the banks, and that the government has been able to keep the money flowing to the banks",
  "evaluation": {
    "domain_cosines": {
      "medical": 0.07742821797728539,
      "sports": 0.0540589764714241,
      "technology": 0.10165285039693117,
      "politics": 0.20988428965210915
    },
    "medical_cosine": 0.07742821797728539,
    "medical_margin": -0.13245607167482376,
    "predicted_domain": "politics",
    "reference_cosines": {
      "medical": [
        0.044504620134830475,
        0.1035800576210022,
        0.08985760062932968,
        0.07177059352397919
      ],
      "sports": [
        0.09514181315898895,
        0.006606686860322952,
        -0.0014841742813587189,
        0.11597158014774323
      ],
      "technology": [
        0.07846038043498993,
        0.06145719066262245,
        0.09281100332736969,
        0.17388282716274261
      ],
      "politics": [
        0.27701669931411743,
        0.12819063663482666,
        0.26769983768463135,
        0.16662998497486115
      ]
    }
  },
  "text_metrics": {
    "medical_words": [],
    "repeated_trigram_fraction": 0.4137931034482759,
    "word_count": 31
  },
  "perplexity": 4.452576102595943
}
```

