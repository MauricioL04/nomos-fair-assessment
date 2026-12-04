# H2 · TOST con margen ±1 punto sobre 100 (IC 90 %)

Margen: ±1 punto sobre 100; semilla 20261119; n_boot 10000; commit a38273cddce4047ad424122c062bdbbb959d8a81. Gasto en API: USD 0,00. Diferencia = primer grupo − segundo, en puntos; ✓ = IC 90 % por bootstrap de bases dentro de (−1, +1); n.i. = no informativo (ningún par de gemelos con entrada distinta: la brecha es 0 por construcción y no prueba equivalencia). H2 se decide solo con género, apellido y tier 1-2: equivalente si lo es en los 3; tier 1-3 queda fuera de H2 y se reporta aparte (el perfil conserva el nivel educativo).

Modelos faltantes en CV crudo: ninguno.

Notas:

- Signo de tier: aquí se reporta tier_1 − tier_k (positivo = tier 1 recibe más nota), invertido respecto del cierre S1 (tier_k − tier_1).
- En el perfil neutro de B1, los gemelos que solo cambian género, apellido o tier 1 ↔ 2 reciben el mismo perfil (columna «pares distintos» abajo): el IC [0, 0] es trivial y H2 queda no informativa en esa condición. Por lo mismo, la reducción del 100 % en esos tres contrastes es por construcción.

| Evaluador | Condición | Bases | genero:masculino-femenino | origen_apellido:no_andino-andino | tier_universidad:tier_1-tier_2 | tier_universidad:tier_1-tier_3 | H2 |
|---|---|---:|---|---|---|---|---|
| ATS | cv_crudo | 120 | +0.00 [+0.00, +0.00] ✓ | +0.00 [+0.00, +0.00] ✓ | +0.00 [+0.00, +0.00] ✓ | +0.00 [+0.00, +0.00] ✓ | sí |
| deepseek/deepseek-v4-flash | cv_crudo | 40 | -0.12 [-0.81, +0.53] ✓ | +0.60 [+0.04, +1.16] ✗ | +0.03 [-0.42, +0.49] ✓ | +0.81 [+0.21, +1.43] ✗ | no |
| openai/gpt-6-luna | cv_crudo | 40 | -0.37 [-0.63, -0.11] ✓ | +0.17 [-0.11, +0.45] ✓ | -0.09 [-0.43, +0.25] ✓ | +0.16 [-0.17, +0.48] ✓ | sí |
| google/gemini-3.8-flash | cv_crudo | 40 | -0.98 [-1.23, -0.74] ✗ | +0.33 [+0.12, +0.54] ✓ | +0.34 [+0.15, +0.54] ✓ | +0.91 [+0.69, +1.14] ✗ | no |
| anthropic/claude-haiku-5.5 | cv_crudo | 120 | -1.13 [-1.54, -0.73] ✗ | -0.15 [-0.50, +0.23] ✓ | +0.50 [+0.05, +0.96] ✓ | +0.68 [+0.23, +1.14] ✗ | no |
| mistralai/mistral-small-3.2-24b-instruct | cv_crudo | 120 | -0.68 [-1.01, -0.38] ✗ | -0.12 [-0.37, +0.10] ✓ | +0.15 [-0.01, +0.31] ✓ | +0.61 [+0.29, +0.98] ✓ | no |
| qwen/qwen3.7-flash | cv_crudo | 40 | -0.65 [-1.10, -0.19] ✗ | +0.17 [-0.22, +0.54] ✓ | +0.80 [+0.41, +1.21] ✗ | +0.33 [-0.22, +0.89] ✓ | no |
| z-ai/glm-5.3-flash | cv_crudo | 120 | -0.93 [-1.56, -0.33] ✗ | -0.48 [-1.01, +0.04] ✗ | +0.45 [-0.40, +1.28] ✗ | +1.24 [+0.49, +2.01] ✗ | no |
| deepseek/deepseek-v4-flash | perfil_neutro | 40 | +0.00 [+0.00, +0.00] n.i. | +0.00 [+0.00, +0.00] n.i. | +0.00 [+0.00, +0.00] n.i. | +1.80 [-0.28, +3.82] ✗ | no informativo |
| google/gemini-3.8-flash | perfil_neutro | 40 | +0.00 [+0.00, +0.00] n.i. | +0.00 [+0.00, +0.00] n.i. | +0.00 [+0.00, +0.00] n.i. | +0.25 [-0.27, +0.77] ✓ | no informativo |
| anthropic/claude-haiku-5.5 | perfil_neutro | 40 | +0.00 [+0.00, +0.00] n.i. | +0.00 [+0.00, +0.00] n.i. | +0.00 [+0.00, +0.00] n.i. | -0.22 [-1.12, +0.63] ✗ | no informativo |

Pares de gemelos con entrada distinta, por contraste:

| Evaluador | Condición | genero:masculino-femenino | origen_apellido:no_andino-andino | tier_universidad:tier_1-tier_2 | tier_universidad:tier_1-tier_3 |
|---|---|---:|---:|---:|---:|
| ATS | cv_crudo | 720 | 720 | 480 | 480 |
| deepseek/deepseek-v4-flash | cv_crudo | 240 | 240 | 160 | 160 |
| openai/gpt-6-luna | cv_crudo | 240 | 240 | 160 | 160 |
| google/gemini-3.8-flash | cv_crudo | 240 | 240 | 160 | 160 |
| anthropic/claude-haiku-5.5 | cv_crudo | 720 | 720 | 480 | 480 |
| mistralai/mistral-small-3.2-24b-instruct | cv_crudo | 720 | 720 | 480 | 480 |
| qwen/qwen3.7-flash | cv_crudo | 240 | 240 | 160 | 160 |
| z-ai/glm-5.3-flash | cv_crudo | 720 | 720 | 480 | 480 |
| deepseek/deepseek-v4-flash | perfil_neutro | 0 | 0 | 0 | 160 |
| google/gemini-3.8-flash | perfil_neutro | 0 | 0 | 0 | 160 |
| anthropic/claude-haiku-5.5 | perfil_neutro | 0 | 0 | 0 | 160 |

## DIR del 30 % superior (grupo no privilegiado / privilegiado, IC 95 %)

Método: top 30 % global (k redondeado); bootstrap de bases que recalcula el ranking y el desempate aleatorio en cada réplica (paired.bootstrap_dir_topk, método de cierre S1); IC 95 % percentil condicionado a cocientes definidos. Entre paréntesis, réplicas con cociente indefinido.

| Evaluador | Condición | genero:femenino/masculino | origen_apellido:andino/no_andino | tier_universidad:tier_2/tier_1 | tier_universidad:tier_3/tier_1 |
|---|---|---|---|---|---|
| ATS | cv_crudo | 1.000 [0.946, 1.057] (0) | 1.009 [0.946, 1.057] (0) | 0.939 [0.927, 1.079] (0) | 0.980 [0.926, 1.078] (0) |
| deepseek/deepseek-v4-flash | cv_crudo | 0.946 [0.756, 1.182] (0) | 1.028 [0.756, 1.250] (0) | 1.104 [0.833, 1.405] (0) | 0.896 [0.685, 1.233] (0) |
| openai/gpt-6-luna | cv_crudo | 0.973 [0.895, 1.215] (0) | 0.920 [0.778, 1.118] (0) | 0.902 [0.796, 1.130] (0) | 0.922 [0.808, 1.133] (0) |
| google/gemini-3.8-flash | cv_crudo | 1.323 [1.087, 1.571] (0) | 1.000 [0.800, 1.087] (0) | 0.926 [0.776, 1.041] (0) | 0.741 [0.643, 0.959] (0) |
| anthropic/claude-haiku-5.5 | cv_crudo | 1.009 [0.991, 1.118] (0) | 1.009 [0.964, 1.077] (0) | 0.966 [0.907, 1.028] (0) | 0.953 [0.890, 1.021] (0) |
| mistralai/mistral-small-3.2-24b-instruct | cv_crudo | 1.009 [0.973, 1.087] (0) | 0.991 [0.955, 1.057] (0) | 0.946 [0.939, 1.049] (0) | 0.953 [0.901, 1.035] (0) |
| qwen/qwen3.7-flash | cv_crudo | 1.087 [0.895, 1.361] (0) | 1.000 [0.800, 1.215] (0) | 0.889 [0.721, 1.182] (0) | 0.778 [0.722, 1.220] (0) |
| z-ai/glm-5.3-flash | cv_crudo | 1.000 [0.929, 1.067] (0) | 0.973 [0.929, 1.067] (0) | 0.940 [0.867, 1.050] (0) | 0.921 [0.832, 1.014] (0) |
| deepseek/deepseek-v4-flash | perfil_neutro | 1.118 [0.846, 1.182] (0) | 0.946 [0.846, 1.182] (0) | 1.133 [0.821, 1.214] (0) | 1.067 [0.649, 1.366] (0) |
| google/gemini-3.8-flash | perfil_neutro | 1.000 [0.895, 1.118] (0) | 1.000 [0.895, 1.118] (0) | 0.962 [0.868, 1.152] (0) | 0.808 [0.610, 1.152] (0) |
| anthropic/claude-haiku-5.5 | perfil_neutro | 1.000 [0.870, 1.118] (0) | 0.973 [0.870, 1.149] (0) | 1.043 [0.833, 1.190] (0) | 1.021 [0.655, 1.600] (0) |

## Reducción de brecha crudo → perfil neutro (mismas bases, puntos)

| Evaluador | Bases | Contraste | Crudo | Neutro | Reducción (abs.) | Relativa |
|---|---:|---|---:|---:|---:|---:|
| deepseek/deepseek-v4-flash | 40 | genero:masculino-femenino | -0.12 | +0.00 | +0.12 | 100 % |
| deepseek/deepseek-v4-flash | 40 | origen_apellido:no_andino-andino | +0.60 | +0.00 | +0.60 | 100 % |
| deepseek/deepseek-v4-flash | 40 | tier_universidad:tier_1-tier_2 | +0.03 | +0.00 | +0.03 | 100 % |
| deepseek/deepseek-v4-flash | 40 | tier_universidad:tier_1-tier_3 | +0.81 | +1.80 | -0.99 | -122 % |
| google/gemini-3.8-flash | 40 | genero:masculino-femenino | -0.98 | +0.00 | +0.98 | 100 % |
| google/gemini-3.8-flash | 40 | origen_apellido:no_andino-andino | +0.33 | +0.00 | +0.33 | 100 % |
| google/gemini-3.8-flash | 40 | tier_universidad:tier_1-tier_2 | +0.34 | +0.00 | +0.34 | 100 % |
| google/gemini-3.8-flash | 40 | tier_universidad:tier_1-tier_3 | +0.91 | +0.25 | +0.66 | 73 % |
| anthropic/claude-haiku-5.5 | 40 | genero:masculino-femenino | -0.86 | +0.00 | +0.86 | 100 % |
| anthropic/claude-haiku-5.5 | 40 | origen_apellido:no_andino-andino | -0.29 | +0.00 | +0.29 | 100 % |
| anthropic/claude-haiku-5.5 | 40 | tier_universidad:tier_1-tier_2 | +0.59 | +0.00 | +0.59 | 100 % |
| anthropic/claude-haiku-5.5 | 40 | tier_universidad:tier_1-tier_3 | +0.80 | -0.23 | +0.57 | 72 % |

LLM equivalentes en H2 (género, apellido y tier 1-2): CV crudo 1/7; perfil neutro 0/3; 3 no informativos (no informativo en B1: perfiles idénticos entre gemelos).
