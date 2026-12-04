"""Pesos del P común (S1 y S3) sin panel de expertos, sobre sesiones SIMULADAS de las personas B2.

Uso (sin API): python experiments/pesos_b2_simulado.py --salida data/results/pesos_simulado_20261030

ADVERTENCIA: B2 es solo especificación (data/synthetic/B2_personas/personas.json); no se ha corrido
ninguna sesión con juez real. Aquí cada sesión se SIMULA con S_j ~ Uniforme(rango esperado de la
persona). Los pesos que salen reflejan los rangos que el equipo escribió, no las señales de
candidatos. Sirve para probar el procedimiento y ver su sensibilidad, no para reportar pesos.

P1.26: el P común = (w1·S1 + w3·S3) / (w1 + w3) vale para todos y S2 no entra en P, así que los
esquemas se calculan solo sobre S1 y S3. P3 (sin_ia, sin evidencia de S2) entra en la corrida
(docs/Plan_Arquitectura.md §2.6, ADR-P126).

Esquemas: pesos iguales (línea base), CRITIC, entropía y fiabilidad (ICC entre sesiones de una
misma persona). Un reporte AHP del panel (experiments/juicio_expertos.py) se suma con --ahp.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nomos.scoring.fusion import pesos_comunes
from nomos.scoring.objective_weights import (
    bootstrap_reliability_weights,
    bootstrap_weights,
    critic_weights,
    entropy_weights,
    icc1,
    reliability_weights,
)
from nomos.scoring.weight_comparison import compare_weightings
from nomos.scoring.weights import load_weights

PERSONAS = Path(__file__).resolve().parents[1] / "data" / "synthetic" / "B2_personas" / "personas.json"
SIGNALS = ("S1", "S3")  # P1.26: las señales del P común
IGUALES = (0.5, 0.5)


def cargar_rangos(path: Path = PERSONAS) -> tuple[dict[str, np.ndarray], list[str]]:
    """Rangos esperados [S1, S3] por persona; deja fuera a las que no tienen alguna de las dos."""
    personas = json.loads(path.read_text(encoding="utf-8"))["personas"]
    rangos, excluidas = {}, []
    for p in personas:
        esperado = p["esperado"]
        if any(not isinstance(esperado[s], list) for s in SIGNALS):
            excluidas.append(f"{p['id']} {p['nombre']}: {esperado}")
            continue
        rangos[p["id"]] = np.array([esperado[s] for s in SIGNALS], dtype=float)
    return rangos, excluidas


def simular(rangos: dict[str, np.ndarray], sesiones: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Sesiones simuladas: matriz (personas·sesiones) × señales y la persona de cada fila."""
    rng = np.random.default_rng(seed)
    filas, grupos = [], []
    for pid, r in rangos.items():
        filas.append(rng.uniform(r[:, 0], r[:, 1], size=(sesiones, len(r))))
        grupos += [pid] * sesiones
    return np.vstack(filas), np.array(grupos)


def esquemas(matrix: np.ndarray, grupos: np.ndarray, replicas: int, seed: int) -> dict:
    critic = bootstrap_weights(matrix, critic_weights, replicas=replicas, seed=seed)
    entropia = bootstrap_weights(matrix, entropy_weights, replicas=replicas, seed=seed)
    fiab = bootstrap_reliability_weights(matrix, grupos, replicas=replicas, seed=seed)

    def pack(b) -> dict:
        return {
            "pesos": dict(zip(SIGNALS, b.weights, strict=True)),
            "ic95": {s: [lo, hi] for s, lo, hi in zip(SIGNALS, b.ci_low, b.ci_high, strict=True)},
            "replicas_validas": b.replicas,
        }

    return {"critic": pack(critic), "entropia": pack(entropia), "fiabilidad_snr": pack(fiab)}


def sensibilidad(rangos: dict[str, np.ndarray], sesiones: int, seed: int) -> dict:
    """Pesos al quitar una persona a la vez: muestra cuánto depende el resultado de quién entra."""
    out = {}
    for quitar in rangos:
        resto = {k: v for k, v in rangos.items() if k != quitar}
        m, g = simular(resto, sesiones, seed)
        out[f"sin_{quitar}"] = {
            "critic": dict(zip(SIGNALS, critic_weights(m), strict=True)),
            "fiabilidad_snr": dict(zip(SIGNALS, reliability_weights(m, g), strict=True)),
        }
    return out


def correr(
    sesiones: int = 9, replicas: int = 1000, seed: int = 0, poblacion: int = 5000, ahp: tuple[float, ...] | None = None
) -> dict:
    rangos, excluidas = cargar_rangos()
    m, g = simular(rangos, sesiones, seed)
    pob_m, pob_g = simular(rangos, poblacion, seed + 1)  # muestra grande: lo que implica el diseño
    est = esquemas(m, g, replicas, seed)
    pesos = {
        "iguales": IGUALES,
        "critic": tuple(est["critic"]["pesos"].values()),
        "entropia": tuple(est["entropia"]["pesos"].values()),
        "fiabilidad_snr": tuple(est["fiabilidad_snr"]["pesos"].values()),
    }
    if ahp is not None:
        pesos["ahp"] = ahp
    comparaciones = {
        f"{a}_vs_{b}": compare_weightings(m, pesos[a], pesos[b], etiquetas=SIGNALS)
        for a, b in [("critic", "fiabilidad_snr"), ("iguales", "critic"), ("iguales", "fiabilidad_snr")]
    }
    if ahp is not None:
        comparaciones |= {f"ahp_vs_{b}": compare_weightings(m, ahp, pesos[b], etiquetas=SIGNALS)
                          for b in ("critic", "fiabilidad_snr")}
    return {
        "ADVERTENCIA": "DATOS SIMULADOS desde los rangos esperados de B2; no son pesos de candidatos. Procedimiento, no resultado.",
        "n_sesiones": len(m),
        "personas_incluidas": list(rangos),
        "personas_excluidas": excluidas,
        "sesiones_por_persona": sesiones,
        "seed": seed,
        "icc_por_senal": {s: icc1(m[:, j], g) for j, s in enumerate(SIGNALS)},
        "muestra_del_diseno": est,
        "poblacion_del_diseno": {
            "sesiones_por_persona": poblacion,
            "critic": dict(zip(SIGNALS, critic_weights(pob_m), strict=True)),
            "entropia": dict(zip(SIGNALS, entropy_weights(pob_m), strict=True)),
            "fiabilidad_snr": dict(zip(SIGNALS, reliability_weights(pob_m, pob_g), strict=True)),
        },
        "sensibilidad_quitando_una_persona": sensibilidad(rangos, sesiones, seed),
        "comparaciones_en_la_muestra": comparaciones,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sesiones", type=int, default=9, help="sesiones por persona (la especificación usa 9)")
    p.add_argument("--replicas", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ahp", type=Path, help="reporte de juicio_expertos.py, cuando exista el panel")
    p.add_argument("--salida", type=Path, help="carpeta donde guardar resultados.json")
    args = p.parse_args()

    ahp = pesos_comunes(load_weights(args.ahp)) if args.ahp else None
    reporte = correr(args.sesiones, args.replicas, args.seed, ahp=ahp)
    text = json.dumps(reporte, ensure_ascii=False, indent=2)
    if args.salida:
        args.salida.mkdir(parents=True, exist_ok=True)
        (args.salida / "resultados.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
