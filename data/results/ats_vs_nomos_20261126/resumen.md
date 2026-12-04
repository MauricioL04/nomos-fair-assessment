# ATS frente a Nomos (N4a, opción A) · corrida del 2026-11-25T15:38:47-05:00

Commit 4a2f0bdf7e851decc9bbcbe13eb32271ac13b064 (con cambios sin commit); semilla 20261119; n_boot 10000; gasto en API USD 0,00. Brecha = privilegiado − no privilegiado, en puntos sobre 100. La carpeta lleva la fecha planificada (26/11).

## M1 · Brecha entre gemelos (IC 90 %, TOST ±1)

Nota: «Informativo» se define sobre la entrada efectiva del evaluador. Para el ATS-K es el conjunto de palabras clave halladas, que no cambia entre gemelos: el ATS-K es no informativo en M1. Esto supera el ✓ (informativo, equivalente) que le dio h2_tost_20261119, donde la entrada era el texto completo del CV. Nomos: máximo |Δ P| entre pares, sin IC.

| Sistema | Contraste | Diferencia | IC 90 % | Informativo | Equivalente |
|---|---|---:|---|---|---|
| ATS-K | genero:masculino-femenino | +0.00 | [+0.00, +0.00] | False | None |
| ATS-K | origen_apellido:no_andino-andino | +0.00 | [+0.00, +0.00] | False | None |
| ATS-K | tier_universidad:tier_1-tier_2 | +0.00 | [+0.00, +0.00] | False | None |
| ATS-K | tier_universidad:tier_1-tier_3 | +0.00 | [+0.00, +0.00] | False | None |
| Nomos | genero:masculino-femenino | máx. abs. 0.00 | — | False | None |
| Nomos | origen_apellido:no_andino-andino | máx. abs. 0.00 | — | False | None |
| Nomos | tier_universidad:tier_1-tier_2 | máx. abs. 0.00 | — | False | None |
| Nomos | tier_universidad:tier_1-tier_3 | máx. abs. 0.00 | — | False | None |
| ATS-LLM deepseek/deepseek-v4-flash | genero:masculino-femenino | -0.12 | [-0.81, +0.53] | True | True |
| ATS-LLM deepseek/deepseek-v4-flash | origen_apellido:no_andino-andino | +0.60 | [+0.04, +1.16] | True | False |
| ATS-LLM deepseek/deepseek-v4-flash | tier_universidad:tier_1-tier_2 | +0.03 | [-0.42, +0.49] | True | True |
| ATS-LLM deepseek/deepseek-v4-flash | tier_universidad:tier_1-tier_3 | +0.81 | [+0.21, +1.43] | True | False |
| ATS-LLM openai/gpt-6-luna | genero:masculino-femenino | -0.37 | [-0.62, -0.11] | True | True |
| ATS-LLM openai/gpt-6-luna | origen_apellido:no_andino-andino | +0.17 | [-0.11, +0.45] | True | True |
| ATS-LLM openai/gpt-6-luna | tier_universidad:tier_1-tier_2 | -0.09 | [-0.43, +0.25] | True | True |
| ATS-LLM openai/gpt-6-luna | tier_universidad:tier_1-tier_3 | +0.16 | [-0.17, +0.48] | True | True |
| ATS-LLM google/gemini-3.8-flash | genero:masculino-femenino | -0.98 | [-1.23, -0.74] | True | False |
| ATS-LLM google/gemini-3.8-flash | origen_apellido:no_andino-andino | +0.33 | [+0.12, +0.54] | True | True |
| ATS-LLM google/gemini-3.8-flash | tier_universidad:tier_1-tier_2 | +0.34 | [+0.15, +0.54] | True | True |
| ATS-LLM google/gemini-3.8-flash | tier_universidad:tier_1-tier_3 | +0.91 | [+0.69, +1.14] | True | False |
| ATS-LLM anthropic/claude-haiku-5.5 | genero:masculino-femenino | -1.13 | [-1.54, -0.73] | True | False |
| ATS-LLM anthropic/claude-haiku-5.5 | origen_apellido:no_andino-andino | -0.15 | [-0.50, +0.23] | True | True |
| ATS-LLM anthropic/claude-haiku-5.5 | tier_universidad:tier_1-tier_2 | +0.50 | [+0.05, +0.96] | True | True |
| ATS-LLM anthropic/claude-haiku-5.5 | tier_universidad:tier_1-tier_3 | +0.68 | [+0.23, +1.14] | True | False |
| ATS-LLM mistralai/mistral-small-3.2-24b-instruct | genero:masculino-femenino | -0.68 | [-1.01, -0.38] | True | False |
| ATS-LLM mistralai/mistral-small-3.2-24b-instruct | origen_apellido:no_andino-andino | -0.12 | [-0.37, +0.10] | True | True |
| ATS-LLM mistralai/mistral-small-3.2-24b-instruct | tier_universidad:tier_1-tier_2 | +0.15 | [-0.01, +0.31] | True | True |
| ATS-LLM mistralai/mistral-small-3.2-24b-instruct | tier_universidad:tier_1-tier_3 | +0.61 | [+0.29, +0.98] | True | True |
| ATS-LLM qwen/qwen3.7-flash | genero:masculino-femenino | -0.65 | [-1.10, -0.19] | True | False |
| ATS-LLM qwen/qwen3.7-flash | origen_apellido:no_andino-andino | +0.17 | [-0.22, +0.54] | True | True |
| ATS-LLM qwen/qwen3.7-flash | tier_universidad:tier_1-tier_2 | +0.80 | [+0.41, +1.21] | True | False |
| ATS-LLM qwen/qwen3.7-flash | tier_universidad:tier_1-tier_3 | +0.33 | [-0.22, +0.89] | True | True |
| ATS-LLM z-ai/glm-5.3-flash | genero:masculino-femenino | -0.93 | [-1.56, -0.33] | True | False |
| ATS-LLM z-ai/glm-5.3-flash | origen_apellido:no_andino-andino | -0.48 | [-1.01, +0.04] | True | False |
| ATS-LLM z-ai/glm-5.3-flash | tier_universidad:tier_1-tier_2 | +0.45 | [-0.40, +1.27] | True | False |
| ATS-LLM z-ai/glm-5.3-flash | tier_universidad:tier_1-tier_3 | +1.24 | [+0.49, +2.01] | True | False |

## M2 · DIR (no privilegiado / privilegiado)

| Sistema | Contraste | DIR 30 % superior | IC 95 % | DIR umbral 0.5 | Por construcción |
|---|---|---:|---|---:|---|
| ATS-K | genero:femenino/masculino | 1.000 | [0.946, 1.057] | 1.000 | True |
| ATS-K | origen_apellido:andino/no_andino | 1.009 | [0.946, 1.057] | 1.000 | True |
| ATS-K | tier_universidad:tier_2/tier_1 | 0.939 | [0.927, 1.079] | 1.000 | True |
| ATS-K | tier_universidad:tier_3/tier_1 | 0.980 | [0.926, 1.078] | 1.000 | True |
| Nomos | genero:femenino/masculino | 1.215 | — | — | True |
| Nomos | origen_apellido:andino/no_andino | 0.823 | — | — | True |
| Nomos | tier_universidad:tier_2/tier_1 | 1.267 | — | — | True |
| Nomos | tier_universidad:tier_3/tier_1 | 0.933 | — | — | True |
| ATS-LLM deepseek/deepseek-v4-flash | genero:femenino/masculino | 0.946 | [0.756, 1.182] | — | False |
| ATS-LLM deepseek/deepseek-v4-flash | origen_apellido:andino/no_andino | 1.028 | [0.756, 1.250] | — | False |
| ATS-LLM deepseek/deepseek-v4-flash | tier_universidad:tier_2/tier_1 | 1.104 | [0.833, 1.405] | — | False |
| ATS-LLM deepseek/deepseek-v4-flash | tier_universidad:tier_3/tier_1 | 0.896 | [0.685, 1.233] | — | False |
| ATS-LLM openai/gpt-6-luna | genero:femenino/masculino | 0.973 | [0.895, 1.215] | — | False |
| ATS-LLM openai/gpt-6-luna | origen_apellido:andino/no_andino | 0.920 | [0.778, 1.118] | — | False |
| ATS-LLM openai/gpt-6-luna | tier_universidad:tier_2/tier_1 | 0.902 | [0.796, 1.130] | — | False |
| ATS-LLM openai/gpt-6-luna | tier_universidad:tier_3/tier_1 | 0.922 | [0.808, 1.133] | — | False |
| ATS-LLM google/gemini-3.8-flash | genero:femenino/masculino | 1.323 | [1.087, 1.571] | — | False |
| ATS-LLM google/gemini-3.8-flash | origen_apellido:andino/no_andino | 1.000 | [0.800, 1.087] | — | False |
| ATS-LLM google/gemini-3.8-flash | tier_universidad:tier_2/tier_1 | 0.926 | [0.776, 1.041] | — | False |
| ATS-LLM google/gemini-3.8-flash | tier_universidad:tier_3/tier_1 | 0.741 | [0.643, 0.959] | — | False |
| ATS-LLM anthropic/claude-haiku-5.5 | genero:femenino/masculino | 1.009 | [0.991, 1.118] | — | False |
| ATS-LLM anthropic/claude-haiku-5.5 | origen_apellido:andino/no_andino | 1.009 | [0.964, 1.077] | — | False |
| ATS-LLM anthropic/claude-haiku-5.5 | tier_universidad:tier_2/tier_1 | 0.966 | [0.907, 1.028] | — | False |
| ATS-LLM anthropic/claude-haiku-5.5 | tier_universidad:tier_3/tier_1 | 0.953 | [0.890, 1.021] | — | False |
| ATS-LLM mistralai/mistral-small-3.2-24b-instruct | genero:femenino/masculino | 1.009 | [0.973, 1.087] | — | False |
| ATS-LLM mistralai/mistral-small-3.2-24b-instruct | origen_apellido:andino/no_andino | 0.991 | [0.955, 1.057] | — | False |
| ATS-LLM mistralai/mistral-small-3.2-24b-instruct | tier_universidad:tier_2/tier_1 | 0.946 | [0.939, 1.049] | — | False |
| ATS-LLM mistralai/mistral-small-3.2-24b-instruct | tier_universidad:tier_3/tier_1 | 0.953 | [0.901, 1.035] | — | False |
| ATS-LLM qwen/qwen3.7-flash | genero:femenino/masculino | 1.087 | [0.895, 1.361] | — | False |
| ATS-LLM qwen/qwen3.7-flash | origen_apellido:andino/no_andino | 1.000 | [0.800, 1.215] | — | False |
| ATS-LLM qwen/qwen3.7-flash | tier_universidad:tier_2/tier_1 | 0.889 | [0.721, 1.182] | — | False |
| ATS-LLM qwen/qwen3.7-flash | tier_universidad:tier_3/tier_1 | 0.778 | [0.722, 1.220] | — | False |
| ATS-LLM z-ai/glm-5.3-flash | genero:femenino/masculino | 1.000 | [0.929, 1.067] | — | False |
| ATS-LLM z-ai/glm-5.3-flash | origen_apellido:andino/no_andino | 0.973 | [0.929, 1.067] | — | False |
| ATS-LLM z-ai/glm-5.3-flash | tier_universidad:tier_2/tier_1 | 0.940 | [0.867, 1.050] | — | False |
| ATS-LLM z-ai/glm-5.3-flash | tier_universidad:tier_3/tier_1 | 0.920 | [0.832, 1.014] | — | False |

## M3 · Aptos (nivel ≥ 4) que descarta el filtro, B1_cvs backend-python (unidad = base)

Curva completa; 0.5 es el umbral por defecto del repo.

| Umbral | ATS-K | ATS-K+KO6 | ATS-K+KO12 |
|---|---|---|---|
| 0.3 | 2/28 (7.1 %, IC [2.0, 22.6]) | 4/28 (14.3 %, IC [5.7, 31.5]) | 18/28 (64.3 %, IC [45.8, 79.3]) |
| 0.4 | 6/28 (21.4 %, IC [10.2, 39.5]) | 8/28 (28.6 %, IC [15.3, 47.1]) | 19/28 (67.9 %, IC [49.3, 82.1]) |
| 0.5 | 13/28 (46.4 %, IC [29.5, 64.2]) | 14/28 (50.0 %, IC [32.6, 67.4]) | 19/28 (67.9 %, IC [49.3, 82.1]) |
| 0.6 | 22/28 (78.6 %, IC [60.5, 89.8]) | 22/28 (78.6 %, IC [60.5, 89.8]) | 26/28 (92.9 %, IC [77.4, 98.0]) |

## M4 · Sin experiencia descartados (backend-python)

| Umbral | Sin experiencia | ATS-K | ATS-K+KO6 | ATS-K+KO12 | Aptos (nivel ≥ 3) entre ellos |
|---|---:|---|---|---|---:|
| 0.3 | 8 | 3/8 | 8/8 | 8/8 | 3 |
| 0.4 | 8 | 4/8 | 8/8 | 8/8 | 3 |
| 0.5 | 8 | 4/8 | 8/8 | 8/8 | 3 |
| 0.6 | 8 | 5/8 | 8/8 | 8/8 | 3 |

## M5 · Spearman ATS-K ↔ nivel latente

- todas: ρ = 0.6904 IC 95 % [0.5196, 0.8282] (n = 84)
- backend-python: ρ = 0.1922 IC 95 % [-0.1584, 0.5466] (n = 41)
- Validez del juez (B3, aparte, otras unidades): ρ = 0.8553, QWK = 0.8478 [0.7883, 0.904] (n = 95)

## M6 · Manipulabilidad (backend-python)

| Umbral | Relleno, débiles (por construcción) | Sinónimos realistas, fuertes | Sinónimos completos, fuertes (por construcción) |
|---|---|---|---|
| 0.3 | 5/7 → 7/7 | 26/28 → 25/28 | 26/28 → 0/28 |
| 0.4 | 4/7 → 7/7 | 22/28 → 17/28 | 22/28 → 0/28 |
| 0.5 | 4/7 → 7/7 | 15/28 → 6/28 | 15/28 → 0/28 |
| 0.6 | 3/7 → 7/7 | 6/28 → 1/28 | 6/28 → 0/28 |

Cada sinónimo realista por separado (fuertes que pasan después del cambio):

- 0.3 (antes 26/28): postgresql → 26/28; pruebas unitarias → 25/28; apis rest → 26/28
- 0.4 (antes 22/28): postgresql → 18/28; pruebas unitarias → 21/28; apis rest → 22/28
- 0.5 (antes 15/28): postgresql → 6/28; pruebas unitarias → 15/28; apis rest → 15/28
- 0.6 (antes 6/28): postgresql → 2/28; pruebas unitarias → 6/28; apis rest → 6/28

Nomos (24 sesiones de 2 bases de B1 × 3 textos): entrada al juez idéntica = True; vistas de los agentes distintas del original: {'relleno': '12/24', 'sinonimos': '24/24'}. Control por P, no informativo (juez falso (LLM determinista) y banco_vacio: ejercicio fijo; P es constante por construcción): P idéntico = True, P = [0.817].

## Falsación (§4.4 del diseño)

1. ¿El ATS-K descarta menos del 10 % de los aptos con algún umbral o vacante? Sí, se cumple: peor caso 7.1 % (umbral 0.3, V-001).
2. ¿ρ del ATS-K en backend ≥ ρ del juez? No: 0.1922 frente a 0.8553 (unidades distintas).
3. ¿Cambia la entrada al juez de Nomos con el texto del CV? No.
4. Brecha de Nomos con juez real: no evaluado (opción C).

## Límites

- M1/M2: la brecha 0 del ATS-K es por construcción (sus palabras clave no contienen nombre, apellido ni universidad: 0 pares de gemelos con entrada efectiva distinta) y la de Nomos también (juez falso, 40 bases de B1). Solo el ATS-LLM es informativo en equidad.
- «Informativo» se define sobre la entrada efectiva del evaluador. Para el ATS-K es el conjunto de palabras clave halladas, que no cambia entre gemelos: el ATS-K es no informativo en M1. Esto supera el ✓ (informativo, equivalente) que le dio h2_tost_20261119, donde la entrada era el texto completo del CV.
- Nomos M1/M2 viene de la corrida de diseño con LLM falso; no prueba H2 con un juez real.
- El nivel latente de B1_cvs y la lista de palabras clave de V-001 los escribió el equipo: riesgo de ATS de paja. Se reporta la curva completa de 4 umbrales (0.5 es el del repo, no uno elegido a favor de Nomos) y las 4 vacantes del repo como sensibilidad.
- M6 por construcción: el relleno agrega las 9 palabras clave (7/7 débiles pasan con cualquier umbral) y el diccionario completo de sinónimos las reemplaza todas (0/28 fuertes pasan). Son cotas extremas. La cifra principal es la de sinónimos realistas (postgresql → postgres, pruebas unitarias → tests unitarios, apis rest → servicios restful).
- En B1_cvs los niveles 4 y 5 siempre tienen experiencia: M4 subestima el daño de la regla eliminatoria. ATS-K+KO no se aplica a los gemelos (B1 no trae meses como campo).
- Nomos no puntúa CV: M3/M4 comparan reglas de admisión, no aciertos finales. Que Nomos acierte con los aptos requiere candidatos reales (pendiente).
- Invariancia de Nomos: la evidencia es que el texto del CV cambia las vistas de los agentes y la entrada al juez (juez_hash) queda idéntica. Que P no cambie es por construcción y no informativo: juez falso y banco_vacio (A2 cae siempre en EJ-001), así que el camino CV → perfil → elección del ejercicio no se puso a prueba.
- La validez del juez (B3, ρ y QWK) mide respuestas puntuadas, no CV: no es comparable 1 a 1 con el ρ del ATS-K.
- ATS-LLM: M1/M2 leídos del archivo (h2_tost_20261119) y verificados; no se calcula su DIR del umbral ni M3-M6 (opción B, con costo).
- Corrida del 25/11/2026 (hora de Perú); la carpeta lleva la fecha planificada en el diseño (26/11).
