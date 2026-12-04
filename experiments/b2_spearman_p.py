"""B2 real (EJ-001): valor p por permutación del Spearman nivel esperado vs S1, S2, S3 y P.

rho sale de `runner.spearman` (con empates, igual que `recuperacion`). El valor p permuta el nivel
esperado entre las sesiones con valor (S2 es None si la sesión no usó la IA) y cuenta
p = (k + 1) / (N + 1). Sin API ni scipy:

    PYTHONPATH=src .venv/Scripts/python.exe experiments/b2_spearman_p.py
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from nomos.simulation.runner import ResultadoSesion, _rangos, spearman

ROOT = Path(__file__).resolve().parents[1]
CARPETA = ROOT / "data/results/b2_real_20261128"
SEMILLA = 20261128
PERMUTACIONES = 100_000
SENALES = ("s1", "s2", "s3", "puntaje")


def cargar(ruta: Path) -> list[ResultadoSesion]:
    return [ResultadoSesion(**json.loads(linea))
            for linea in ruta.read_text(encoding="utf-8").splitlines()]


def calcular(sesiones: list[ResultadoSesion], permutaciones: int = PERMUTACIONES,
             semilla: int = SEMILLA) -> dict:
    rng = np.random.default_rng(semilla)
    out = {}
    for k in SENALES:
        pares = [(s.nivel_esperado, getattr(s, k)) for s in sesiones if getattr(s, k) is not None]
        niveles, valores = (list(t) for t in zip(*pares, strict=True))
        rx, ry = np.array(_rangos(niveles)), np.array(_rangos(valores))
        rx, ry = rx - rx.mean(), ry - ry.mean()
        norma = np.sqrt((rx @ rx) * (ry @ ry))
        obs = (rx @ ry) / norma  # sin redondear, para comparar con las permutaciones
        perm = rng.permuted(np.tile(rx, (permutaciones, 1)), axis=1) @ ry / norma
        eps = 1e-12
        out[k] = {
            "rho": spearman(niveles, valores),
            "n": len(pares),
            "p_bilateral": (int((np.abs(perm) >= abs(obs) - eps).sum()) + 1) / (permutaciones + 1),
            "p_unilateral_positiva": (int((perm >= obs - eps).sum()) + 1) / (permutaciones + 1),
        }
    return out


def main() -> None:
    fuente = CARPETA / "b2_ej001.json"
    resultado = {
        "fuente": "data/results/b2_real_20261128/b2_ej001.json",
        "fuente_sha256_lf": hashlib.sha256(fuente.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        "metodo": "permutación del nivel esperado entre sesiones con valor; p = (k+1)/(N+1)",
        "permutaciones": PERMUTACIONES,
        "semilla": SEMILLA,
        "senales": calcular(cargar(fuente)),
    }
    texto = json.dumps(resultado, ensure_ascii=False, indent=2) + "\n"
    (CARPETA / "spearman_p.json").write_bytes(texto.encode("utf-8"))
    print(texto)


if __name__ == "__main__":
    main()
