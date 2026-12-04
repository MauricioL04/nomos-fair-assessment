"""Compara pesos AHP (expertos) con pesos objetivos (CRITIC o entropía) sobre los mismos candidatos.

P1.26: se comparan los pesos del P común, sobre S1 y S3. S2 no entra en P, así que la columna s2
puede faltar o venir vacía y los candidatos sin IA entran. El AHP pasa por `pesos_comunes`.

Uso (sin API):
  python experiments/comparar_pesos.py senales.csv --ahp analisis.json --salida comparacion.json
  python experiments/comparar_pesos.py senales.csv --ahp-pesos 0.5 0.3 0.2

Entrada: CSV con columnas s1,s3 (una fila por candidato; s2 se ignora) o JSON con una lista de
objetos {"s1":..,"s3":..}. Sin identidad ni demografía.
--ahp acepta el reporte de experiments/juicio_expertos.py (se rechaza si aplicable=false).
Sin --ahp ni --ahp-pesos se usan pesos iguales (1/2, 1/2) y el reporte queda marcado como provisional:
sirve para probar el flujo, no para reportar resultados.

El resultado es descriptivo: no decide cuál esquema usar. Fijar el principal y la regla de
decisión antes de ver los datos reales (docs/Plan_Arquitectura.md, sección 2.6).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nomos.scoring.fusion import pesos_comunes
from nomos.scoring.objective_weights import bootstrap_weights, critic_weights, entropy_weights
from nomos.scoring.weight_comparison import compare_weightings
from nomos.scoring.weights import load_weights

METODOS = {"critic": critic_weights, "entropia": entropy_weights}
CLAVES = ("s1", "s3")
ETIQUETAS = ("S1", "S3")


def cargar_senales(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
    elif path.suffix.lower() == ".json":
        rows = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(rows, list):
            raise TypeError("El JSON debe ser una lista de candidatos")
    else:
        raise ValueError("Se requiere un archivo .csv o .json")
    try:
        matrix = np.array([[float(r[c]) for c in CLAVES] for r in rows])
    except KeyError as e:
        raise ValueError(f"Falta la columna {e} (se esperan {', '.join(CLAVES)})") from e
    if matrix.size and (matrix.min() < 0 or matrix.max() > 1):
        raise ValueError("Las señales deben estar en [0, 1]")
    return matrix


def pesos_ahp(args: argparse.Namespace) -> tuple[tuple[float, float], str]:
    """(w1', w3') del P común a partir de los tres pesos AHP."""
    if args.ahp:
        return pesos_comunes(load_weights(args.ahp)), f"AHP: {args.ahp}"
    if args.ahp_pesos:
        return pesos_comunes(args.ahp_pesos), "AHP: pesos indicados por línea de comandos"
    return (0.5, 0.5), "PROVISIONAL: pesos iguales; no reportar"


def comparar(matrix: np.ndarray, ahp: tuple[float, ...], metodo: str, replicas: int, k: int | None, seed: int) -> dict:
    boot = bootstrap_weights(matrix, METODOS[metodo], replicas=replicas, seed=seed)
    return {
        "metodo_objetivo": metodo,
        "pesos_objetivos": dict(zip(ETIQUETAS, boot.weights, strict=True)),
        "ic95_objetivos": {
            s: [lo, hi] for s, lo, hi in zip(ETIQUETAS, boot.ci_low, boot.ci_high, strict=True)
        },
        "replicas_validas": boot.replicas,
        "comparacion": compare_weightings(matrix, ahp, boot.weights, k=k, etiquetas=ETIQUETAS),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("senales", type=Path)
    p.add_argument("--ahp", type=Path, help="reporte de juicio_expertos.py")
    p.add_argument("--ahp-pesos", type=float, nargs=3, metavar=("W1", "W2", "W3"))
    p.add_argument("--metodo", choices=METODOS, default="critic")
    p.add_argument("--replicas", type=int, default=1000)
    p.add_argument("--k", type=int, help="tamaño del top-k (por defecto 20%% de los candidatos)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--salida", type=Path)
    args = p.parse_args()

    matrix = cargar_senales(args.senales)
    ahp, origen = pesos_ahp(args)
    report = {"origen_ahp": origen, "provisional": origen.startswith("PROVISIONAL"), "seed": args.seed}
    report |= comparar(matrix, ahp, args.metodo, args.replicas, args.k, args.seed)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.salida:
        args.salida.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
