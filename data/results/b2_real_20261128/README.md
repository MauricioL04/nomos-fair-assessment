# B2 real, EJ-001 (27-28/11/2026)

Lote B2 con LLM reales: 15 sesiones de EJ-001, 5 personas simuladas × 3.

- Candidato simulado: `deepseek/deepseek-v4-flash`.
- A3 (asistente): `anthropic/claude-haiku-5.5`, `max_tokens` 8000. 0 respuestas vacías en las 15 sesiones.
- Juez: `deepseek/deepseek-v4-flash`. A1: local.
- Código: commit `09ecade`. Costo del lote: unos USD 0.21.
- Comando:
  `PYTHONIOENCODING=utf-8 python -m nomos.simulation --ejercicio EJ-001 --por-persona 3 --confirmo-costo --tope-usd 1.0 --out data/results/b2_real_20261128/b2_ej001.json`

`b2_ej001.json` es JSONL (una sesión por línea). `b2_ej001.resumen.json` se generó antes de que
`recuperacion` promediara `respuestas_asistente_vacias`, por eso esa métrica no aparece en el
resumen; los 15 valores por sesión son 0. Lo recalcula
`pytest tests/test_fuentes_articulo.py::test_b2_real_ej001`.
