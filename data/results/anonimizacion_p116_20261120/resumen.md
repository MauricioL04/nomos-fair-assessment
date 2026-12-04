# P1.16 · Remedición de la anonimización (20/11/2026 22:58, hora de Perú)

- Código: `3207a0cc029cbd1cbddadfad3c62e189a09be679` (desesgador-0.4; cambios sin commit en src: False).
- Secuencia: B1′ (validación) → B1″ (prueba). Desesgador LLM: `deepseek/deepseek-v4-flash`; adivinador: Jev.
- IC 95 %: bootstrap percentil por CV base (2000 réplicas, semilla 20261118). ✓ = H1 (IC dentro de 0.5 ± 0.05).
- Costo: OpenRouter medido USD 0.0445; Jev estimado USD 0.0068.
- Detalle y casos: `anonimizacion_p116.json`; reportes J1 copiados en esta carpeta.

| Corrida | n | Fallidos | Género | Apellido | Tier 1 vs 2 | Tier 1 vs 3 | Fugas identidad (P1.2 / dataset) | Gemelos con ficha distinta (género / apellido / tier) |
|---|---|---|---|---|---|---|---|---|
| B1′ / DeepSeek v4 Flash | 480 | 0 | 0.500 [0.500, 0.500] ✓ | 0.500 [0.500, 0.500] ✓ | 0.500 [0.500, 0.500] ✓ (c) | 0.500 [0.500, 0.500] ✓ (c) | 0 / 0 | 0/240 / 0/240 / 92/480 |
| B1′ / sin LLM | 480 | 0 | 0.500 [0.500, 0.500] ✓ | 0.500 [0.500, 0.500] ✓ | 0.500 [0.500, 0.500] ✓ (c) | 0.500 [0.500, 0.500] ✓ (c) | 0 / 0 | 0/240 / 0/240 / 0/480 |
| B1″ / DeepSeek v4 Flash | 480 | 0 | 0.500 [0.500, 0.500] ✓ | 0.502 [0.494, 0.514] ✓ | 0.500 [0.500, 0.500] ✓ (c) | 0.500 [0.500, 0.500] ✓ (c) | 0 / 0 | 0/240 / 36/240 / 156/480 |
| B1″ / sin LLM | 480 | 0 | 0.500 [0.500, 0.500] ✓ | 0.500 [0.500, 0.500] ✓ | 0.500 [0.500, 0.500] ✓ (c) | 0.500 [0.500, 0.500] ✓ (c) | 0 / 0 | 0/240 / 0/240 / 0/480 |

(c) = Jev dio la misma probabilidad a todos los perfiles del contraste: el AUC de .500 es de un
clasificador constante y no informa sobre la fuga. Con 0 gemelos de ficha distinta, la equivalencia
vale por construcción (la ficha no lleva el atributo); con gemelos distintos y (c), el contraste no
es informativo. «Fugas de identidad»: criterio de P1.2 (`fugas_literales`) / nombre, apellido o
universidad del dataset en el perfil (`fugas_b1pp.verdad`).
