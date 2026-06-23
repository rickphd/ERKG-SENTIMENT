# Mistral-7B Prompt Interfaces

Base model: `mistralai/Mistral-7B-Instruct-v0.2`

This document specifies the prompt interfaces used for the Mistral-7B experiments reported in the paper. The label mapping is:

| Label id | Text label |
|---:|---|
| 0 | `NEGATIVO` |
| 1 | `NEUTRO` |
| 2 | `POSITIVO` |

During QLoRA training, `{label}` is filled with the target text label and the instruction tokens are masked with `-100`. During inference, the prompt is truncated after `[/INST]`, and the model generates the label with greedy decoding (`do_sample=False`, `max_new_tokens=10`).

The input text field is:

```text
titulo_limpio + ". " + texto_limpio
```

If `texto_limpio` is empty, only `titulo_limpio` is used.

## BSL Prompt

```text
[INST] Analiza el sentimiento del siguiente post de Reddit sobre Inteligencia Artificial.

Clasifica el sentimiento como:
- NEGATIVO: Críticas, preocupaciones, miedos hacia la IA
- NEUTRO: Discusión técnica, preguntas, información objetiva
- POSITIVO: Entusiasmo, beneficios, optimismo sobre la IA

Post:
{text}

Sentimiento: [/INST] {label}
```

Associated result files:

```text
results/mistral/Mistral_BSL_test_metrics.json
results/mistral/Mistral_BSL_test_predictions.csv
```

## Canonical ENR Prompt

```text
[INST] Analiza el sentimiento del siguiente post de Reddit sobre Inteligencia Artificial.

Contexto adicional (conceptos detectados en ontología):
- IA Positivo: {ont_ia_pos} | IA Negativo: {ont_ia_neg}
- ML Positivo: {ont_ml_pos} | Tecnología Positivo: {ont_tec_pos}
- Futuro Positivo: {ont_fut_pos} | Datos Positivo: {ont_dat_pos}

Post:
{text}

Clasifica el sentimiento como NEGATIVO, NEUTRO, o POSITIVO.

Sentimiento: [/INST] {label}
```

The placeholders are populated from `data/gold/gold_enriched_ontology.parquet`:

| Prompt placeholder | Column |
|---|---|
| `{ont_ia_pos}` | `ont_InteligenciaArtificial_Positivo` |
| `{ont_ia_neg}` | `ont_InteligenciaArtificial_Negativo` |
| `{ont_ml_pos}` | `ont_AprendizajeAutomatico_Positivo` |
| `{ont_tec_pos}` | `ont_Tecnologia_Positivo` |
| `{ont_fut_pos}` | `ont_Futuro_Positivo` |
| `{ont_dat_pos}` | `ont_Datos_Positivo` |

Missing values are treated as zero.

Associated result files:

```text
results/mistral/Mistral_ENR_test_metrics.json
results/mistral/Mistral_ENR_test_predictions.csv
```

## Selective Canonical-Signals ENR Prompt

This interface uses the canonical ENR cue set and includes the ontology block only when at least one of the six canonical ENR cues is active. Otherwise, it uses the BSL prompt format.

Associated result files:

```text
results/mistral/Mistral_ENR_SELECTIVE_CANONICAL_SIGNALS_test_metrics.json
results/mistral/Mistral_ENR_SELECTIVE_CANONICAL_SIGNALS_test_predictions.csv
```

## Balanced Selective ENR Prompt

This is the Mistral-7B ENR interface used in the main cross-family comparison. It uses a polarity-balanced set of six ontology cues and includes the ontology block only when at least one cue is active. Otherwise, it uses the BSL prompt format.

| Polarity | Column |
|---|---|
| Positive | `ont_InteligenciaArtificial_Positivo` |
| Positive | `ont_Tecnologia_Positivo` |
| Positive | `ont_Futuro_Positivo` |
| Negative | `ont_InteligenciaArtificial_Negativo` |
| Negative | `ont_Tecnologia_Negativo` |
| Negative | `ont_Futuro_Negativo` |

When active cues are present, the ontology block has the following form:

```text
Contexto semántico detectado por la ontología:
Señales ontológicas positivas detectadas:
- La ontología detecta una asociación positiva relacionada con inteligencia artificial.

Señales ontológicas negativas detectadas:
- La ontología detecta una asociación negativa relacionada con tecnología.

Usa este contexto solo como evidencia auxiliar. No clasifiques el post como
POSITIVO o NEGATIVO únicamente porque aparece una señal ontológica. La etiqueta
final debe depender del tono del post completo.
```

The lines in the block depend on the active cues for each post.

Associated result files:

```text
results/mistral/Mistral_ENR_BALANCED_test_metrics.json
results/mistral/Mistral_ENR_BALANCED_test_predictions.csv
```

The balanced selective ENR metrics file records the test-set cue-activation counts:

```json
"has_nonzero_enr_features_counts": {
  "False": 299,
  "True": 24
}
```

## Prediction Parsing

Generated text is converted to the numeric class by searching the uppercase output:

| Generated text contains | Assigned label |
|---|---:|
| `NEGATIVO` | 0 |
| `NEUTRO` | 1 |
| `POSITIVO` | 2 |
| None of the above | 1 |

The fallback label is `NEUTRO`.
