"""Resumen de la Ecuación 8 (validación one-shot) desde los reportes versionados.

Recalcula, con el mismo código de `nomos.validation.one_shot`, por ejercicio y modelo: intentos
válidos, no concluyentes, ocultas superadas (media y máximo), si algún intento resolvió todo y
cuántos (`Attempt.full_solve`), fallo medio y aceptado (τ del reporte, 0.30). Gratis: no llama a ninguna API.

Uso:
    PYTHONPATH=src .venv/Scripts/python.exe experiments/resumen_ec8.py [carpeta]
"""

import hashlib
import json
import sys
from pathlib import Path

from nomos.validation.one_shot import Attempt, ValidationResult

CARPETA = Path("data/results/ec8_oneshot_20261127")


def resumir(carpeta: Path) -> dict:
    salida = {}
    for ruta in sorted(carpeta.glob("EJ-*.json")):
        crudo = ruta.read_bytes().replace(b"\r\n", b"\n")
        rep = json.loads(crudo)
        intentos = [Attempt(**a) for a in rep["intentos"]]
        res = ValidationResult(rep["exercise_id"], rep["umbral"], rep["temperatura"], intentos,
                               rep["huella_archivos"], rep["exploracion"])
        por_modelo = {}
        for m, v in res.per_model().items():
            suyos = [a for a in intentos if a.model == m]
            por_modelo[m] = {
                "intentos_validos": v["valid_attempts"],
                "no_concluyentes": sum(a.invalid_reason == "no_concluyente" for a in suyos),
                "ocultas_media": v["mean_hidden_pass_rate"],
                "ocultas_max": v["max_hidden_pass_rate"],
                "resolvio_todo": any(a.full_solve for a in suyos),
                "intentos_resolvio_todo": sum(a.full_solve for a in suyos),
            }
        salida[rep["exercise_id"]] = {
            "reporte": ruta.name,
            "sha256_lf": hashlib.sha256(crudo).hexdigest(),
            "huella_archivos": res.huella_archivos,
            "umbral": res.threshold,
            "fallo_medio": res.mean_hidden_fail_rate,
            "algun_intento_resolvio_todo": res.any_full_solve,
            "concluyente": res.conclusive,
            "no_concluyentes": res.no_concluyentes,
            "aceptado": res.accepted,
            "por_modelo": por_modelo,
        }
    return salida


if __name__ == "__main__":
    carpeta = Path(sys.argv[1]) if len(sys.argv) > 1 else CARPETA
    texto = json.dumps(resumir(carpeta), ensure_ascii=False, indent=2) + "\n"
    with (carpeta / "resumen.json").open("w", encoding="utf-8", newline="\n") as f:
        f.write(texto)
    print(texto)
