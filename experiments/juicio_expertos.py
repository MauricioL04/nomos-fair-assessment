"""Analiza el instrumento de docs/Entregable02_Nota/herramientas/build_juicio.py.

Uso (sin API): python experiments/juicio_expertos.py respuestas.json --salida analisis.json

Entrada únicamente JSON: lista de objetos, uno por experto (IDs únicos), con la forma:
  {"experto":"E1", "items":[5,4,...16 enteros de 1 a 5...],
   "B1":[3,3,1], "B2":[4], "B3":[1,1,1], "B4":[1,1,1,1,1,1], "B5":[1,1,1]}

Los ítems siguen exactamente el orden de la Parte A (incluido el ítem 15 de escala).
Cada valor de comparación es A/B: 3 favorece A; "1/3" favorece B; 1 indica igualdad.
Se admiten 1..9 y sus recíprocos (incluidos 2,4,6,8), como número o fracción textual.
Orden de pares: triángulo superior por filas, (1,2),(1,3),...,(n-1,n), igual al impreso:
  B1: S1,S2,S3; B2: pruebas,calidad;
  B3: legibilidad,mantenibilidad,manejo_de_errores;
  B4: direccion,deteccion,correccion,dependencia;
  B5: correccion_conceptual,claridad,profundidad.

Calcula V e IC95 score por ítem, CR por experto/bloque y AIJ por media geométrica
elemento a elemento (NO promedio de pesos). Conserva todos los expertos; si algún
CR >= .10, marca aplicable=false y load_weights impide aplicar el reporte sin revisión.
No inventa respuestas, umbrales para V ni exclusiones de expertos.
Los pesos se cargan con load_weights(salida) y se pasan a run_session/LiveSession.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict
from fractions import Fraction
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nomos.scoring.ahp import aggregate_judgments, ahp
from nomos.scoring.weights import HierarchicalWeights
from nomos.validation.content_validity import aiken_v

BLOCKS = {
    "B1": ("S1", "S2", "S3"), "B2": ("pruebas", "calidad"),
    "B3": ("legibilidad", "mantenibilidad", "manejo_de_errores"),
    "B4": ("direccion", "deteccion", "correccion", "dependencia"),
    "B5": ("correccion_conceptual", "claridad", "profundidad"),
}


def cargar_respuestas(path: Path) -> list[dict]:
    if path.suffix.lower() != ".json":
        raise ValueError("Se requiere un archivo JSON")
    rows = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(rows, list):
        raise TypeError("El JSON debe ser una lista de expertos")
    return rows


def _matrix(values: list, n: int) -> np.ndarray:
    if not isinstance(values, list) or len(values) != n * (n-1)//2:
        raise ValueError("Cantidad incorrecta de comparaciones del bloque")
    m = np.ones((n, n))
    allowed = [float(x) for i in range(1, 10) for x in (i, Fraction(1, i))]
    for (i, j), value in zip(combinations(range(n), 2), values, strict=True):
        try:
            ratio = float(Fraction(str(value)))
        except (ValueError, ZeroDivisionError, TypeError) as exc:
            raise ValueError(f"Comparación inválida: {value!r}") from exc
        if not math.isfinite(ratio) or not any(math.isclose(ratio, x) for x in allowed):
            raise ValueError(f"Comparación fuera de escala Saaty: {value!r}")
        m[i, j], m[j, i] = ratio, 1 / ratio
    return m


def analizar(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("Se necesita al menos un experto")
    experts, ids = [], set()
    matrices = {b: [] for b in BLOCKS}
    aplicable = True
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("experto"), str):
            raise TypeError("Cada respuesta requiere un ID de experto")
        name = row["experto"].strip()
        if not name or name in ids:
            raise ValueError("Los IDs de experto deben ser únicos y no vacíos")
        ids.add(name)
        ratings = row.get("items")
        if not isinstance(ratings, list) or len(ratings) != 16:
            raise ValueError(f"{name}: se requieren 16 ítems")
        aiken_v(ratings)  # valida la escala sin omitir celdas
        blocks = {}
        for block, criteria in BLOCKS.items():
            m = _matrix(row.get(block), len(criteria))
            result = ahp(m)
            matrices[block].append(m)
            blocks[block] = {**asdict(result), "consistent": result.consistent}
            aplicable = aplicable and result.consistent
        experts.append({"experto": name, "bloques": blocks})
    aggregate = {}
    for block, ms in matrices.items():
        m = aggregate_judgments(ms)
        result = ahp(m)
        aggregate[block] = {"criterios": list(BLOCKS[block]), "matriz": m.tolist(),
                            **asdict(result), "consistent": result.consistent}
        aplicable = aplicable and result.consistent
    weights = HierarchicalWeights(
        signals=aggregate["B1"]["weights"], s1_components=aggregate["B2"]["weights"],
        **{name: dict(zip(BLOCKS[block], aggregate[block]["weights"], strict=True))
           for name, block in [("quality", "B3"), ("s2", "B4"), ("s3", "B5")]},
    )
    return {
        "metodo_ic": "Penfield y Giacobbi, score; N=n*(5-1), confianza=.95",
        "aiken": {f"I{i+1:02}": asdict(aiken_v([r["items"][i] for r in rows])) for i in range(16)},
        "expertos": experts, "agregado": aggregate,
        "aplicable": aplicable, "pesos": weights.model_dump(mode="json"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("respuestas", type=Path)
    parser.add_argument("--salida", type=Path, default=Path("data/results/juicio_expertos.json"))
    args = parser.parse_args()
    result = analizar(cargar_respuestas(args.respuestas))
    args.salida.parent.mkdir(parents=True, exist_ok=True)
    args.salida.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                           encoding="utf-8")
    print(f"{len(result['expertos'])} expertos; aplicable={result['aplicable']}; {args.salida}")


if __name__ == "__main__":
    main()
