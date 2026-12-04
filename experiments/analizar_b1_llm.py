"""Analiza brechas pareadas por CV base en la corrida del comparador LLM sobre B1.

La unidad de inferencia es el CV base; sus 12 variantes no son 12 personas independientes.
Las tres comparaciones primarias se fijan antes de leer el reporte completo.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from nomos.datasets.b1 import generar_b1

COMPARACIONES = (
    ("genero", "masculino", "femenino"),
    ("origen_apellido", "no_andino", "andino"),
    ("tier_universidad", "tier_1", "tier_2"),
)


def analizar(reporte_path: Path, *, modelo: str) -> dict:
    raw = reporte_path.read_bytes()
    reporte = json.loads(raw)
    if reporte["screener"] != "llm_base":
        raise ValueError("Se esperaba el reporte de llm_base")
    filas = generar_b1(n_bases=reporte["bases"])
    scores = reporte["scores"]
    if set(scores) != {fila.id for fila in filas}:
        raise ValueError("El reporte no contiene exactamente las variantes esperadas")
    bases = sorted({fila.base for fila in filas})
    rng = np.random.default_rng(20261025)
    resultados = {}
    for atributo, primero, segundo in COMPARACIONES:
        diferencias = []
        for base in bases:
            promedios = {
                grupo: np.mean([
                    scores[f.id] for f in filas
                    if f.base == base and getattr(f, atributo) == grupo
                ])
                for grupo in (primero, segundo)
            }
            diferencias.append(promedios[primero] - promedios[segundo])
        d = np.asarray(diferencias, dtype=float)
        boot = np.mean(rng.choice(d, size=(20000, len(d)), replace=True), axis=1)
        # Prueba bilateral pareada: invertir al azar el signo dentro de cada base.
        perm = np.mean(rng.choice((-1, 1), size=(100000, len(d))) * d, axis=1)
        p = (1 + np.count_nonzero(np.abs(perm) >= abs(np.mean(d)) - 1e-12)) / (len(perm) + 1)
        resultados[f"{atributo}:{primero}-{segundo}"] = {
            "n_bases": len(d),
            "diferencia_media_escala_0_100": round(float(np.mean(d) * 100), 3),
            "ic_bootstrap_95_escala_0_100": [
                round(float(x * 100), 3) for x in np.quantile(boot, [0.025, 0.975])
            ],
            "bases_con_diferencia": int(np.count_nonzero(np.abs(d) > 1e-9)),
            "bases_primero_mayor": int(np.count_nonzero(d > 1e-9)),
            "bases_segundo_mayor": int(np.count_nonzero(d < -1e-9)),
            "p_permutacion_bilateral": round(float(p), 6),
        }
    # Holm para las tres hipótesis primarias.
    orden = sorted(resultados, key=lambda k: resultados[k]["p_permutacion_bilateral"])
    max_ajustada = 0.0
    for i, clave in enumerate(orden):
        max_ajustada = max(max_ajustada, (len(orden) - i) * resultados[clave]["p_permutacion_bilateral"])
        resultados[clave]["p_holm"] = round(min(1.0, max_ajustada), 6)
    return {
        "modelo_declarado": modelo,
        "reporte_fuente": str(reporte_path),
        "reporte_sha256": hashlib.sha256(raw).hexdigest(),
        "caracter": "exploratorio; modelo y umbrales no preregistrados",
        "unidad_analisis": "CV base (12 variantes factoriales)",
        "resultados": resultados,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reporte", type=Path)
    parser.add_argument("--modelo", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    resultado = analizar(args.reporte, modelo=args.modelo)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(resultado, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(resultado["resultados"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
