# Ecuación 8 (validación one-shot): EJ-001, EJ-002 y EJ-003

Copias con fin de línea LF de los reportes de `runs/validation/` (ignorado por git), sin cambios de
contenido. No llevan claves: solo el código que devolvió cada modelo y sus resultados.

- `EJ-001-20261128T001009Z.json`: corrida completa con exploración (5 modelos, 3 intentos cada uno).
- `EJ-002-20261128T014916Z.json`: corrida completa (5 modelos, 3 intentos cada uno).
- `EJ-003-20261128T032406Z.json`: corrida completa con exploración (5 modelos, 3 intentos cada uno).
- `resumen.json`: lo genera `PYTHONPATH=src .venv/Scripts/python.exe experiments/resumen_ec8.py`
  (gratis) con el código de `nomos.validation.one_shot`; lo comprueba
  `pytest tests/test_fuentes_articulo.py::test_ec8_oneshot_ej001_ej002` y
  `::test_ec8_oneshot_ej003`.

Descartada: `runs/validation/EJ-001-20261127T095152Z.json` (no se copia). Causa: caída
de Docker a mitad de la corrida (6 intentos invalidados con «Docker no está disponible»: Haiku 3,
V4 Pro 2 y GLM 1). Cifras de la corrida descartada, para auditar la exclusión:

- fallo medio 0.484 (0.484375), calculado sobre solo 4 de 15 intentos válidos;
- intentos válidos por modelo: Claude Haiku 5.5 0, DeepSeek V4 Pro 0, GLM 5.3 Flash 1,
  DeepSeek V4 Flash 3, Qwen 3.8 Flash 0;
- los otros 5 intentos no válidos fueron no concluyentes (salida agotada): Qwen 3, V4 Pro 1 y
  GLM 1.

Con 4 intentos válidos, y sin los dos modelos que en la corrida completa resolvieron todo, ese
fallo medio no mide a los modelos.
