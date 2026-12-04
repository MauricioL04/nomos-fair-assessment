# Pesos de S1, S2 y S3 desde la literatura meta-analítica (2026-10-30)

**Propuesta pendiente de validar con el asesor. Pesos de predicción bajo supuestos, no pesos de importancia.**
No usan datos de candidatos de Nomos ni opinión de expertos.

Reproducir: `python experiments/pesos_literatura.py --salida data/results/pesos_literatura_20261030`
(semilla 0, 20 000 sorteos Monte Carlo).

## Método

Cada señal se asocia con un predictor de selección meta-analizado y se arma su matriz de
validez e intercorrelaciones:

| Señal | Predictor asociado (supuesto) | Validez ρ | SD de ρ | Fuente |
|---|---|---:|---:|---|
| S1 código | Work sample tests | 0.33 | 0.09 | Sackett et al. (2022), Tabla 1 |
| S2 uso de IA | SJT (behavioral tendency) | 0.26 | 0.12 | ídem |
| S3 comprensión | Entrevista estructurada | 0.42 | 0.19 | ídem |

Intercorrelación S2–S3 = .45 (SD .10), la de SJT–entrevista estructurada de la matriz actualizada
de Berry et al. Las correlaciones S1–S2 y S1–S3 no tienen estimación en las fuentes consultadas y
se sortean en [.18, .45], el rango de correlaciones entre métodos de esa matriz.
Con eso se calculan pesos proporcionales a la validez y pesos relativos (dominancia, Johnson 2000),
la misma técnica que Berry et al. aplican a su matriz. R² del punto central: 0.22.

## Resultados

| Esquema | S1 | S2 | S3 | IC 90 % (S1 · S2 · S3) |
|---|---:|---:|---:|---|
| Proporcional a la validez | 0.327 | 0.257 | 0.416 | [.19,.53] · [.08,.44] · [.15,.60] |
| Pesos relativos (mediana MC) | 0.297 | 0.135 | 0.568 | [.05,.74] · [.04,.57] · [.05,.86] |
| Iguales (línea base) | 0.333 | 0.333 | 0.333 | — |

Sensibilidad a la validez de S2 en los pesos relativos: ρ = .15 → .32 / .08 / .60;
ρ = .26 → .30 / .14 / .57; ρ = .35 → .25 / .27 / .48.

## Lectura

- Los intervalos incluyen 1/3 en las tres señales: **la literatura no distingue estadísticamente estos
  pesos de los iguales.**
- S3 recibe más peso porque la entrevista estructurada es el predictor de mayor validez. S2 baja en
  los pesos relativos porque es el menos válido y está correlacionado con S3 (.45).
- Todo depende de las analogías señal → predictor (A1–A3 en `experiments/pesos_literatura.py`).
  No hay meta-análisis de validez para la fluidez con IA; solo estudios únicos con autorreporte,
  que no se usaron.

## Límites

Validez operacional contra desempeño laboral en general, no en desarrolladores junior. Las fuentes
de Sackett et al. y Berry et al. se leyeron en sus PDF; Johnson (2000) y los demás métodos están
citados de memoria. Los valores no se han congelado en OSF.
