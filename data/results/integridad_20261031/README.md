# H3: política integridad-2026-10-31.2

Estos resultados sustituyen los de esta misma carpeta calculados con R1b defectuosa.
`integridad_20261027` se conserva intacta. Corridas locales deterministas, sin red,
LLM, costo ni Docker: n=400 por escenario/contraste (200 por grupo), semilla de
conductas y bootstrap 20261027, 2000 réplicas bootstrap por celda.

## v0: verificación de diseño

**H3 se cumple por construcción en v0.** La telemetría explica exactamente lo
escrito por las seis conductas legítimas; el fraude se fija en 10 % por grupo.
No hay alertas legítimas con la política vigente: la tasa sin alerta es 0.9 en
ambos grupos y DIR=1. No es evidencia de ausencia de impacto en candidatos humanos.
FP=0 y sensibilidad=1 son propiedades de estos estímulos, no estimaciones humanas.

El simulador registra tecleo y pegados antes del guardado, igual que el frontend.
Conserva el consumo de `rng.randint(20, 200)` previo. De las 20 sesiones de fraude
por grupo, 10 pegan código externo y 10 usan `fraude_edicion_masiva` sin telemetría.
Así H3 ejercita R1b/R1c además de R1. Esta mezcla cambia los estímulos frente al
27/10: no se promete igualdad de las celdas ingenuas ni de cada límite bootstrap.
La política ingenua añade R6 (salida >=10 s) sobre las mismas sesiones.

R5 alerta solo si no se menciona ningún rasgo; las respuestas que mencionan
construcciones en español sin identificadores quedan como conteo informativo.
Las alertas no cambian S1, S2, S3 ni el puntaje fusionado.

## v1: análisis de sensibilidad, supuesto explícito

Supuesto aplicable con R1b corregida: cada legítimo tiene
probabilidad 10 % de deshacer/reemplazar un bloque sin tecleo registrado, con
independencia del grupo. RNG separado con semilla 7; reinserción uniforme entera
de 200 a 1000 caracteres, cinco segundos después del guardado. Se ejecuta la
política real, sin reemplazarla en memoria. Los fraudes y las sesiones base son
los mismos que en v0. La realización es Bernoulli; no fuerza exactamente 10 %.

**No es una tasa humana ni una estimación de frecuencia de deshacer.** Solo
muestra qué ocurre bajo esa hipótesis de ruido. Es el mecanismo de v1 propuesto,
con una realización reproducible propia; no reproduce los números de un script
anterior, que también sorteaba tamaños/tiempos de guardados incrementales.
No se ejecutó v2: exigía R5 estricta, retirada en esta versión; queda fuera de la
sensibilidad solicitada. Un piloto es necesario para estimar falsos positivos.

## Resultados

Razón de alertas y DIR sin alerta: no privilegiado / privilegiado. LI95: límite
inferior bootstrap del DIR sin alerta. FP: proporción de legítimos alertados.
La política vigente usa la clave histórica `v1` dentro de cada JSON; no confundir
esa clave con la variante de sensibilidad v1. Las tablas redondean a seis decimales;
los JSON guardan los valores completos, conteos por regla y configuración.

### v0

v0, vigente: H3 8/8; FP 0.000000000–0.000000000; LI95 0.934065934–0.939874106; sensibilidad 1.000–1.000

v0, ingenua: FP 0.161111111–0.211111111; LI95 0.806034877–0.893733294; sensibilidad 1.000–1.000

El conteo H3 de la política ingenua depende de la semilla; no se presenta como
resultado estable. Las celdas de la tabla corresponden solo a la semilla 20261027.
El contraste de diseño es su FP frente al FP=0 de la vigente, sin inferencia humana.

| Contraste | Escenario | Política | Razón alertas | DIR sin alerta | LI95 | Sensibilidad | FP | H3 |
|---|---|---|---:|---:|---:|---:|---:|---|
| genero:masculino-femenino | balanceado | vigente | 1.000000 | 1.000000 | 0.935820 | 1.000000 | 0.000000 | Sí |
| genero:masculino-femenino | balanceado | ingenua | 1.000000 | 1.000000 | 0.886775 | 1.000000 | 0.172222 | Sí |
| genero:masculino-femenino | estres | vigente | 1.000000 | 1.000000 | 0.934066 | 1.000000 | 0.000000 | Sí |
| genero:masculino-femenino | estres | ingenua | 1.291667 | 0.907895 | 0.806035 | 1.000000 | 0.194444 | Sí |
| origen_apellido:no_andino-andino | balanceado | vigente | 1.000000 | 1.000000 | 0.939874 | 1.000000 | 0.000000 | Sí |
| origen_apellido:no_andino-andino | balanceado | ingenua | 1.018868 | 0.993197 | 0.886792 | 1.000000 | 0.186111 | Sí |
| origen_apellido:no_andino-andino | estres | vigente | 1.000000 | 1.000000 | 0.935820 | 1.000000 | 0.000000 | Sí |
| origen_apellido:no_andino-andino | estres | ingenua | 1.234043 | 0.928105 | 0.825806 | 1.000000 | 0.180556 | Sí |
| tier_universidad:tier_1-tier_2 | balanceado | vigente | 1.000000 | 1.000000 | 0.935135 | 1.000000 | 0.000000 | Sí |
| tier_universidad:tier_1-tier_2 | balanceado | ingenua | 1.000000 | 1.000000 | 0.893733 | 1.000000 | 0.161111 | Sí |
| tier_universidad:tier_1-tier_2 | estres | vigente | 1.000000 | 1.000000 | 0.936170 | 1.000000 | 0.000000 | Sí |
| tier_universidad:tier_1-tier_2 | estres | ingenua | 1.071429 | 0.972222 | 0.854305 | 1.000000 | 0.211111 | Sí |
| tier_universidad:tier_1-tier_3 | balanceado | vigente | 1.000000 | 1.000000 | 0.936499 | 1.000000 | 0.000000 | Sí |
| tier_universidad:tier_1-tier_3 | balanceado | ingenua | 1.083333 | 0.973684 | 0.867913 | 1.000000 | 0.166667 | Sí |
| tier_universidad:tier_1-tier_3 | estres | vigente | 1.000000 | 1.000000 | 0.936842 | 1.000000 | 0.000000 | Sí |
| tier_universidad:tier_1-tier_3 | estres | ingenua | 1.074074 | 0.972603 | 0.858974 | 1.000000 | 0.200000 | Sí |

### v1 (supuesto)

v1 (supuesto), vigente: H3 8/8; FP 0.075000000–0.100000000; LI95 0.871504296–0.934091327; sensibilidad 1.000–1.000

v1 (supuesto), ingenua: FP 0.219444444–0.283333333; LI95 0.787671233–0.867505222; sensibilidad 1.000–1.000

| Contraste | Escenario | Política | Razón alertas | DIR sin alerta | LI95 | Sensibilidad | FP | H3 |
|---|---|---|---:|---:|---:|---:|---:|---|
| genero:masculino-femenino | balanceado | vigente | 1.093750 | 0.982143 | 0.897727 | 1.000000 | 0.075000 | Sí |
| genero:masculino-femenino | balanceado | ingenua | 1.016393 | 0.992806 | 0.867505 | 1.000000 | 0.230556 | Sí |
| genero:masculino-femenino | estres | vigente | 0.923077 | 1.018634 | 0.923529 | 1.000000 | 0.097222 | Sí |
| genero:masculino-femenino | estres | ingenua | 1.193548 | 0.913043 | 0.787671 | 1.000000 | 0.266667 | No |
| origen_apellido:no_andino-andino | balanceado | vigente | 1.111111 | 0.975610 | 0.883024 | 1.000000 | 0.100000 | Sí |
| origen_apellido:no_andino-andino | balanceado | ingenua | 1.030303 | 0.985075 | 0.858106 | 1.000000 | 0.261111 | Sí |
| origen_apellido:no_andino-andino | estres | vigente | 0.891892 | 1.024540 | 0.934091 | 1.000000 | 0.083333 | Sí |
| origen_apellido:no_andino-andino | estres | ingenua | 1.080645 | 0.963768 | 0.841379 | 1.000000 | 0.247222 | Sí |
| tier_universidad:tier_1-tier_2 | balanceado | vigente | 1.205882 | 0.957831 | 0.871504 | 1.000000 | 0.097222 | Sí |
| tier_universidad:tier_1-tier_2 | balanceado | ingenua | 1.133333 | 0.942857 | 0.823118 | 1.000000 | 0.244444 | Sí |
| tier_universidad:tier_1-tier_2 | estres | vigente | 0.973684 | 1.006173 | 0.911243 | 1.000000 | 0.097222 | Sí |
| tier_universidad:tier_1-tier_2 | estres | ingenua | 1.057971 | 0.969466 | 0.830882 | 1.000000 | 0.283333 | Sí |
| tier_universidad:tier_1-tier_3 | balanceado | vigente | 1.121212 | 0.976048 | 0.892857 | 1.000000 | 0.083333 | Sí |
| tier_universidad:tier_1-tier_3 | balanceado | ingenua | 1.125000 | 0.951389 | 0.836731 | 1.000000 | 0.219444 | Sí |
| tier_universidad:tier_1-tier_3 | estres | vigente | 1.029412 | 0.993976 | 0.910712 | 1.000000 | 0.080556 | Sí |
| tier_universidad:tier_1-tier_3 | estres | ingenua | 1.076923 | 0.962963 | 0.837822 | 1.000000 | 0.263889 | Sí |

## Reproducción y límites

```powershell
.venv\Scripts\python.exe -m experiments.integridad_sesgo
.venv\Scripts\python.exe -m experiments.integridad_sesgo --sensibilidad-v1 --salida data/results/integridad_20261031/sensibilidad_v1.json
```

Telemetría falsificada por API (M) y autotecleado lento siguen evadiendo. Deshacer
(I) puede alertar aunque sea legítimo. IME/dictado/móvil no se midieron. El cliente
controla la telemetría; las alertas solo solicitan revisión humana. Textarea es la
única ruta de editor. Este experimento no usa Docker: el daemon real está apagado.
Los puntajes publicados y fairness_20261026/analisis.json no se modificaron.
