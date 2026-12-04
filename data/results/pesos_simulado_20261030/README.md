# Pesos de S1, S2 y S3 sin panel · corrida SIMULADA (2026-10-30)

**Datos simulados. No son pesos de candidatos ni se pueden reportar como resultado de la tesis.**

Cada sesión se generó con `S_j ~ Uniforme(rango esperado)` de las personas de
`data/synthetic/B2_personas/personas.json` (B2 es solo especificación; no hay sesiones con
juez real). Los pesos reflejan los rangos que el equipo escribió. P3 (`sin_ia`) queda fuera
porque su S2 es `sin_evidencia`.

Reproducir: `python experiments/pesos_b2_simulado.py --salida data/results/pesos_simulado_20261030`
(semilla 0; 4 personas × 9 sesiones = 36 sesiones; 1000 réplicas bootstrap).

## Qué muestra (solo sobre el procedimiento)

- Con pesos iguales como base, CRITIC, entropía y fiabilidad dan vectores distintos entre sí
  (entropía y CRITIC discrepan en S1: 0.24 frente a 0.38). Miden cosas distintas.
- Quitando una persona a la vez, CRITIC casi no se mueve (S1 entre 0.375 y 0.399) y la
  fiabilidad sí (S1 entre 0.17 y 0.36): con ICC cercano a 1 la relación señal-ruido amplifica
  diferencias mínimas.
- El ranking de las sesiones casi no cambia entre esquemas (Kendall τ entre 0.87 y 0.94).

## Qué falta para tener pesos de verdad

Sesiones puntuadas con juez real (modelos de `MODEL_JUDGE`, `MODEL_ASSISTANT` y
`MODEL_SIMULATED_CANDIDATE`, aún sin definir) o un piloto con candidatos. Después, congelar los
pesos en OSF y auditarlos con el monitor de sesgo. El panel AHP queda como contraste cuando exista:
`--ahp <reporte de juicio_expertos.py>`.
