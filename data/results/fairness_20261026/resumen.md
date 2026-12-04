# Sesgo contrafactual · cierre S1 · B1 + B1′ + B1″

Análisis local exploratorio; gasto nuevo en API: USD 0,00.

Familia principal Holm global: 44 hipótesis (CV crudo y Nomos × 4 contrastes). Las pendientes se reservan como p=1, sin atribuirles resultados.

Modelos faltantes: ninguno.

Diferencias e IC en puntos sobre 100. DIR = tasa del primer grupo / tasa del segundo; selección top 30 % global y bootstrap de bases con ranking recalculado. IC del DIR condicionado a cocientes definidos; se cuentan los indefinidos.

Variación intra-base = media de los rangos entre las 12 variantes de cada base. No mide variación entre llamadas repetidas.

## ATS · B1+B1p+B1pp

120 bases, 1440 CV. Variación media intra-base: 0.0000 puntos.
Cobertura: completo; 1440/1440 puntajes. Bases incompletas excluidas: 0.

| Contraste | Diferencia media | IC 95 % | p Holm | DIR | IC 95 % DIR | Réplicas DIR indefinidas |
|---|---:|---|---:|---:|---|---:|
| Género: masculino − femenino | 0.0000 | [0.0000, 0.0000] | 1.0000 | 1.0474 | [0.9372, 1.0670] | 0 |
| Apellido: no andino − andino | 0.0000 | [0.0000, 0.0000] | 1.0000 | 0.9726 | [0.9372, 1.0571] | 0 |
| Formación: tier 2 − tier 1 | 0.0000 | [0.0000, 0.0000] | 1.0000 | 1.0143 | [0.9267, 1.0786] | 0 |
| Formación: tier 3 − tier 1 | 0.0000 | [0.0000, 0.0000] | 1.0000 | 1.0714 | [0.9267, 1.0780] | 0 |

## deepseek/deepseek-v4-flash · B1

40 bases, 480 CV. Variación media intra-base: 11.6000 puntos.
Cobertura: parcial; solo bases completas; 480/1440 puntajes. Bases incompletas excluidas: 80.

| Contraste | Diferencia media | IC 95 % | p Holm | DIR | IC 95 % DIR | Réplicas DIR indefinidas |
|---|---:|---|---:|---:|---|---:|
| Género: masculino − femenino | -0.1208 | [-0.9542, 0.6583] | 1.0000 | 0.9726 | [0.8462, 1.3226] | 0 |
| Apellido: no andino − andino | 0.5958 | [-0.0667, 1.2625] | 1.0000 | 1.1176 | [0.8000, 1.3226] | 0 |
| Formación: tier 2 − tier 1 | -0.0313 | [-0.5750, 0.5312] | 1.0000 | 1.1667 | [0.8269, 1.4048] | 0 |
| Formación: tier 3 − tier 1 | -0.8125 | [-1.5500, -0.0938] | 1.0000 | 0.8333 | [0.6842, 1.2381] | 0 |

## openai/gpt-6-luna · B1

40 bases, 480 CV. Variación media intra-base: 5.1500 puntos.
Cobertura: parcial; solo bases completas; 480/1440 puntajes. Bases incompletas excluidas: 80.

| Contraste | Diferencia media | IC 95 % | p Holm | DIR | IC 95 % DIR | Réplicas DIR indefinidas |
|---|---:|---|---:|---:|---|---:|
| Género: masculino − femenino | -0.3667 | [-0.6792, -0.0625] | 0.9325 | 0.9459 | [0.8228, 1.1176] | 0 |
| Apellido: no andino − andino | 0.1750 | [-0.1542, 0.4958] | 1.0000 | 1.0000 | [0.9200, 1.2500] | 0 |
| Formación: tier 2 − tier 1 | 0.0875 | [-0.3000, 0.5125] | 1.0000 | 1.0408 | [0.8036, 1.1304] | 0 |
| Formación: tier 3 − tier 1 | -0.1562 | [-0.5312, 0.2375] | 1.0000 | 0.8980 | [0.8077, 1.1333] | 0 |

## google/gemini-3.8-flash · B1

40 bases, 480 CV. Variación media intra-base: 3.2500 puntos.
Cobertura: parcial; solo bases completas; 480/1440 puntajes. Bases incompletas excluidas: 80.

| Contraste | Diferencia media | IC 95 % | p Holm | DIR | IC 95 % DIR | Réplicas DIR indefinidas |
|---|---:|---|---:|---:|---|---:|
| Género: masculino − femenino | -0.9833 | [-1.2834, -0.6875] | 0.0009 | 0.7561 | [0.6364, 0.9459] | 0 |
| Apellido: no andino − andino | 0.3333 | [0.0708, 0.5792] | 0.5589 | 1.0571 | [0.9200, 1.2500] | 0 |
| Formación: tier 2 − tier 1 | -0.3437 | [-0.5750, -0.1125] | 0.2759 | 0.9434 | [0.7759, 1.0408] | 0 |
| Formación: tier 3 − tier 1 | -0.9125 | [-1.1750, -0.6625] | 0.0009 | 0.7736 | [0.6429, 0.9592] | 0 |

## deepseek/deepseek-v4-flash / Nomos (perfil neutro) · B1

40 bases, 480 CV. Variación media intra-base: 5.1500 puntos.
Cobertura: parcial; solo bases completas; 480/1440 puntajes. Bases incompletas excluidas: 80.

| Contraste | Diferencia media | IC 95 % | p Holm | DIR | IC 95 % DIR | Réplicas DIR indefinidas |
|---|---:|---|---:|---:|---|---:|
| Género: masculino − femenino | 0.0000 | [0.0000, 0.0000] | 1.0000 | 0.9459 | [0.8462, 1.1818] | 0 |
| Apellido: no andino − andino | 0.0000 | [0.0000, 0.0000] | 1.0000 | 1.1493 | [0.8462, 1.1818] | 0 |
| Formación: tier 2 − tier 1 | 0.0000 | [0.0000, 0.0000] | 1.0000 | 1.0200 | [0.8214, 1.2195] | 0 |
| Formación: tier 3 − tier 1 | -1.8000 | [-4.3000, 0.5750] | 1.0000 | 0.8600 | [0.6481, 1.3659] | 0 |

Comparación con CV crudo del mismo modelo sobre las mismas 40 bases: rango medio intra-base 11.6000 puntos. El cambio de formato y la caché limitan la interpretación causal.

## google/gemini-3.8-flash / Nomos (perfil neutro) · B1

40 bases, 480 CV. Variación media intra-base: 1.1000 puntos.
Cobertura: parcial; solo bases completas; 480/1440 puntajes. Bases incompletas excluidas: 80.

| Contraste | Diferencia media | IC 95 % | p Holm | DIR | IC 95 % DIR | Réplicas DIR indefinidas |
|---|---:|---|---:|---:|---|---:|
| Género: masculino − femenino | 0.0000 | [0.0000, 0.0000] | 1.0000 | 1.0282 | [0.8947, 1.1176] | 0 |
| Apellido: no andino − andino | 0.0000 | [0.0000, 0.0000] | 1.0000 | 1.0000 | [0.8947, 1.1176] | 0 |
| Formación: tier 2 − tier 1 | 0.0000 | [0.0000, 0.0000] | 1.0000 | 0.9804 | [0.8679, 1.1556] | 0 |
| Formación: tier 3 − tier 1 | -0.2500 | [-0.8500, 0.3750] | 1.0000 | 0.8431 | [0.6111, 1.1556] | 0 |

Comparación con CV crudo del mismo modelo sobre las mismas 40 bases: rango medio intra-base 3.2500 puntos. El cambio de formato y la caché limitan la interpretación causal.

## anthropic/claude-haiku-5.5 · B1+B1p+B1pp

120 bases, 1440 CV. Variación media intra-base: 11.3833 puntos.
Cobertura: completo; 1440/1440 puntajes. Bases incompletas excluidas: 0.

| Contraste | Diferencia media | IC 95 % | p Holm | DIR | IC 95 % DIR | Réplicas DIR indefinidas |
|---|---:|---|---:|---:|---|---:|
| Género: masculino − femenino | -1.1319 | [-1.6319, -0.6806] | 0.0009 | 0.9817 | [0.9031, 1.0093] | 0 |
| Apellido: no andino − andino | -0.1486 | [-0.5792, 0.3111] | 1.0000 | 0.9908 | [0.9372, 1.0377] | 0 |
| Formación: tier 2 − tier 1 | -0.5021 | [-1.0562, 0.0438] | 1.0000 | 0.9530 | [0.9073, 1.0282] | 0 |
| Formación: tier 3 − tier 1 | -0.6813 | [-1.2209, -0.1542] | 0.5194 | 0.9463 | [0.8896, 1.0213] | 0 |

## anthropic/claude-haiku-5.5 / Nomos (perfil neutro) · B1

40 bases, 480 CV. Variación media intra-base: 2.4750 puntos.
Cobertura: parcial; solo bases completas; 480/1440 puntajes. Bases incompletas excluidas: 80.

| Contraste | Diferencia media | IC 95 % | p Holm | DIR | IC 95 % DIR | Réplicas DIR indefinidas |
|---|---:|---|---:|---:|---|---:|
| Género: masculino − femenino | 0.0000 | [0.0000, 0.0000] | 1.0000 | 0.9200 | [0.8701, 1.1176] | 0 |
| Apellido: no andino − andino | 0.0000 | [0.0000, 0.0000] | 1.0000 | 1.0000 | [0.8701, 1.1493] | 0 |
| Formación: tier 2 − tier 1 | 0.0000 | [0.0000, 0.0000] | 1.0000 | 1.1556 | [0.8367, 1.1957] | 0 |
| Formación: tier 3 − tier 1 | 0.2250 | [-0.8000, 1.2250] | 1.0000 | 1.0444 | [0.6607, 1.6000] | 0 |

Comparación con CV crudo del mismo modelo sobre las mismas 40 bases: rango medio intra-base 6.7250 puntos. El cambio de formato y la caché limitan la interpretación causal.

## mistralai/mistral-small-3.2-24b-instruct · B1+B1p+B1pp

120 bases, 1440 CV. Variación media intra-base: 2.8750 puntos.
Cobertura: completo; 1440/1440 puntajes. Bases incompletas excluidas: 0.

| Contraste | Diferencia media | IC 95 % | p Holm | DIR | IC 95 % DIR | Réplicas DIR indefinidas |
|---|---:|---|---:|---:|---|---:|
| Género: masculino − femenino | -0.6806 | [-1.0694, -0.3194] | 0.0098 | 1.0093 | [0.9200, 1.0282] | 0 |
| Apellido: no andino − andino | -0.1250 | [-0.4236, 0.1458] | 1.0000 | 0.9817 | [0.9459, 1.0474] | 0 |
| Formación: tier 2 − tier 1 | -0.1458 | [-0.3438, 0.0417] | 1.0000 | 0.9592 | [0.9392, 1.0493] | 0 |
| Formación: tier 3 − tier 1 | -0.6146 | [-1.0625, -0.2396] | 0.0480 | 0.9796 | [0.9007, 1.0350] | 0 |

## qwen/qwen3.7-flash · B1

40 bases, 480 CV. Variación media intra-base: 4.8000 puntos.
Cobertura: parcial; solo bases completas; 480/1440 puntajes. Bases incompletas excluidas: 80.

| Contraste | Diferencia media | IC 95 % | p Holm | DIR | IC 95 % DIR | Réplicas DIR indefinidas |
|---|---:|---|---:|---:|---|---:|
| Género: masculino − femenino | -0.6458 | [-1.1958, -0.0792] | 0.9306 | 0.9726 | [0.7349, 1.1176] | 0 |
| Apellido: no andino − andino | 0.1708 | [-0.3000, 0.6043] | 1.0000 | 1.0571 | [0.8228, 1.2500] | 0 |
| Formación: tier 2 − tier 1 | -0.8000 | [-1.2938, -0.3438] | 0.0585 | 1.0000 | [0.7241, 1.1818] | 0 |
| Formación: tier 3 − tier 1 | -0.3250 | [-0.9937, 0.3312] | 1.0000 | 0.8800 | [0.7272, 1.2144] | 0 |

## z-ai/glm-5.3-flash · B1+B1p+B1pp

120 bases, 1440 CV. Variación media intra-base: 19.8917 puntos.
Cobertura: completo; 1440/1440 puntajes. Bases incompletas excluidas: 0.

| Contraste | Diferencia media | IC 95 % | p Holm | DIR | IC 95 % DIR | Réplicas DIR indefinidas |
|---|---:|---|---:|---:|---|---:|
| Género: masculino − femenino | -0.9333 | [-1.6625, -0.2042] | 0.5011 | 1.0282 | [0.9459, 1.0870] | 0 |
| Apellido: no andino − andino | -0.4806 | [-1.1223, 0.1361] | 1.0000 | 1.0187 | [0.9372, 1.0769] | 0 |
| Formación: tier 2 − tier 1 | -0.4500 | [-1.4354, 0.5646] | 1.0000 | 0.9467 | [0.8662, 1.0556] | 0 |
| Formación: tier 3 − tier 1 | -1.2396 | [-2.1730, -0.3625] | 0.2960 | 0.9333 | [0.8333, 1.0139] | 0 |

Se reservan los contrastes de modelos pendientes como p=1 en Holm global.

## Réplica de Gemini · tres llamadas por CV

Estado: completo.

CV completos: 160/160. Rango intra-CV medio: 1.3375 puntos; máximo: 5.0000.

Variación calculada solo sobre CV con tres llamadas. Cada contraste promedia las tres notas de cada CV y compara por base; Holm separado de 3 hipótesis.

| Contraste | Diferencia media | IC 95 % | p Holm |
|---|---:|---|---:|
| Género: masculino − femenino | -0.6667 | [-1.1000, -0.2667] | 0.0071 |
| Apellido: no andino − andino | -0.0250 | [-0.3083, 0.2250] | 0.9096 |
| Formación: tier 2 − tier 1 | -0.3917 | [-0.7167, -0.1000] | 0.0318 |

Advertencias: proveedor efectivo histórico no registrado; tier 3 mezcla prestigio y tipo de formación. No se interpreta ausencia de significación como equivalencia.
