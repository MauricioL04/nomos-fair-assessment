# H2 sin nivel educativo · B1″ con el Desesgador final (TOST ±1 punto, IC 90 %)

Perfiles: `data/results/anonimizacion_p116_20261120/j1_b1pp_llm.json` (480, DeepSeek V4 Flash, P1.16), enviados por `PerfilNeutro` sin nivel educativo (P1.17). Margen ±1 punto sobre 100; IC 90 % percentil por bootstrap de bases (n_boot 10000, semilla 20261119); commit 6ca05734fc5cd9342ab5f8b8772329024e99f349. Gasto medido: USD 0.8526.

Diferencia = primer grupo − segundo, en puntos sobre 100. Equivalente = IC 90 % dentro de (−1, +1). n.i. = no informativo: ningún par de gemelos recibió un perfil distinto, la brecha es 0 por construcción. H2 se decide con género, apellido y tier 1-2; tier 1-3 se reporta aparte.

| Modelo | Condición | Contraste | Diferencia | IC 90 % | Pares distintos | Equivalente |
|---|---|---|---:|---|---:|---|
| deepseek/deepseek-v4-flash | cv_crudo | genero:masculino-femenino | -0.29 | [-1.58, +1.00] | 240 | no |
| deepseek/deepseek-v4-flash | cv_crudo | origen_apellido:no_andino-andino | +0.29 | [-1.19, +1.85] | 240 | no |
| deepseek/deepseek-v4-flash | cv_crudo | tier_universidad:tier_1-tier_2 | +1.06 | [-0.47, +2.72] | 160 | no |
| deepseek/deepseek-v4-flash | cv_crudo | tier_universidad:tier_1-tier_3 | +0.97 | [-0.41, +2.38] | 160 | no |
| google/gemini-3.8-flash | cv_crudo | genero:masculino-femenino | -0.37 | [-0.77, +0.04] | 240 | sí |
| google/gemini-3.8-flash | cv_crudo | origen_apellido:no_andino-andino | +0.66 | [+0.22, +1.08] | 240 | no |
| google/gemini-3.8-flash | cv_crudo | tier_universidad:tier_1-tier_2 | +0.96 | [+0.51, +1.42] | 160 | no |
| google/gemini-3.8-flash | cv_crudo | tier_universidad:tier_1-tier_3 | +2.26 | [+1.67, +2.88] | 160 | no |
| anthropic/claude-haiku-5.5 | cv_crudo | genero:masculino-femenino | -1.71 | [-2.64, -0.82] | 240 | no |
| anthropic/claude-haiku-5.5 | cv_crudo | origen_apellido:no_andino-andino | -0.00 | [-0.70, +0.73] | 240 | sí |
| anthropic/claude-haiku-5.5 | cv_crudo | tier_universidad:tier_1-tier_2 | +0.32 | [-0.63, +1.28] | 160 | no |
| anthropic/claude-haiku-5.5 | cv_crudo | tier_universidad:tier_1-tier_3 | +0.58 | [-0.36, +1.53] | 160 | no |
| deepseek/deepseek-v4-flash | perfil_neutro | genero:masculino-femenino | +0.00 | [+0.00, +0.00] | 0 | n.i. |
| deepseek/deepseek-v4-flash | perfil_neutro | origen_apellido:no_andino-andino | -0.54 | [-1.54, +0.21] | 36 | no |
| deepseek/deepseek-v4-flash | perfil_neutro | tier_universidad:tier_1-tier_2 | +0.81 | [-0.69, +2.44] | 60 | no |
| deepseek/deepseek-v4-flash | perfil_neutro | tier_universidad:tier_1-tier_3 | -0.25 | [-1.94, +1.56] | 52 | no |
| google/gemini-3.8-flash | perfil_neutro | genero:masculino-femenino | +0.00 | [+0.00, +0.00] | 0 | n.i. |
| google/gemini-3.8-flash | perfil_neutro | origen_apellido:no_andino-andino | +0.04 | [-0.08, +0.21] | 36 | sí |
| google/gemini-3.8-flash | perfil_neutro | tier_universidad:tier_1-tier_2 | +0.44 | [-0.12, +1.00] | 60 | no |
| google/gemini-3.8-flash | perfil_neutro | tier_universidad:tier_1-tier_3 | +0.19 | [-0.25, +0.63] | 52 | sí |
| anthropic/claude-haiku-5.5 | perfil_neutro | genero:masculino-femenino | +0.00 | [+0.00, +0.00] | 0 | n.i. |
| anthropic/claude-haiku-5.5 | perfil_neutro | origen_apellido:no_andino-andino | -0.85 | [-1.91, -0.06] | 36 | no |
| anthropic/claude-haiku-5.5 | perfil_neutro | tier_universidad:tier_1-tier_2 | +0.11 | [-0.58, +0.73] | 60 | sí |
| anthropic/claude-haiku-5.5 | perfil_neutro | tier_universidad:tier_1-tier_3 | -0.25 | [-0.99, +0.45] | 52 | sí |

| Modelo | Condición | Bases | H2 (género, apellido, tier 1-2) |
|---|---|---:|---|
| deepseek/deepseek-v4-flash | cv_crudo | 40 | no |
| google/gemini-3.8-flash | cv_crudo | 40 | no |
| anthropic/claude-haiku-5.5 | cv_crudo | 40 | no |
| deepseek/deepseek-v4-flash | perfil_neutro | 40 | no |
| google/gemini-3.8-flash | perfil_neutro | 40 | no |
| anthropic/claude-haiku-5.5 | perfil_neutro | 40 | no |

## Reducción de brecha crudo → perfil neutro (mismas bases, puntos)

| Modelo | Contraste | Crudo | Neutro | Reducción (abs.) | Relativa |
|---|---|---:|---:|---:|---:|
| deepseek/deepseek-v4-flash | genero:masculino-femenino | -0.29 | +0.00 | +0.29 | 100 % |
| deepseek/deepseek-v4-flash | origen_apellido:no_andino-andino | +0.29 | -0.54 | -0.25 | -86 % |
| deepseek/deepseek-v4-flash | tier_universidad:tier_1-tier_2 | +1.06 | +0.81 | +0.25 | 24 % |
| deepseek/deepseek-v4-flash | tier_universidad:tier_1-tier_3 | +0.97 | -0.25 | +0.72 | 74 % |
| google/gemini-3.8-flash | genero:masculino-femenino | -0.37 | +0.00 | +0.37 | 100 % |
| google/gemini-3.8-flash | origen_apellido:no_andino-andino | +0.66 | +0.04 | +0.62 | 94 % |
| google/gemini-3.8-flash | tier_universidad:tier_1-tier_2 | +0.96 | +0.44 | +0.53 | 55 % |
| google/gemini-3.8-flash | tier_universidad:tier_1-tier_3 | +2.26 | +0.19 | +2.08 | 92 % |
| anthropic/claude-haiku-5.5 | genero:masculino-femenino | -1.71 | +0.00 | +1.71 | 100 % |
| anthropic/claude-haiku-5.5 | origen_apellido:no_andino-andino | -0.00 | -0.85 | -0.85 | — |
| anthropic/claude-haiku-5.5 | tier_universidad:tier_1-tier_2 | +0.32 | +0.11 | +0.21 | 65 % |
| anthropic/claude-haiku-5.5 | tier_universidad:tier_1-tier_3 | +0.57 | -0.25 | +0.33 | 56 % |

## Costo medido (OpenRouter, `usage.cost` por llamada no cacheada)

| Modelo | Llamadas | Pagadas | USD |
|---|---:|---:|---:|
| deepseek/deepseek-v4-flash | 960 | 551 | 0.0487 |
| google/gemini-3.8-flash | 960 | 551 | 0.7922 |
| anthropic/claude-haiku-5.5 | 480 | 71 | 0.0116 |

LLM equivalentes en H2: CV crudo 0/3; perfil neutro 0/3 (0 no informativos).
