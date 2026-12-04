"""Pesos de S1, S2 y S3 desde la literatura meta-analítica (sin panel de expertos ni datos de candidatos).

Uso (sin API): python experiments/pesos_literatura.py --salida data/results/pesos_literatura_20261030

Método: se asocia cada señal con un predictor de selección meta-analizado, se arma la matriz de
validez e intercorrelaciones con valores publicados y se calculan (a) pesos proporcionales a la
validez, (b) pesos de regresión y (c) pesos relativos (dominancia, Johnson 2000). La incertidumbre
de la validez (SD de ρ) y de las correlaciones sin estimación se propaga por Monte Carlo.

SUPUESTOS que sostienen el resultado (el equipo debe validarlos, no están probados):
  A1. S1 (tests ocultos + calidad del código) ≈ prueba de muestra de trabajo.
  A2. S2 (decisiones al usar IA: dirección, detección y corrección de errores) ≈ juicio situacional
      (SJT, tendencia conductual). No existe meta-análisis de validez de la fluidez con IA; la
      evidencia encontrada son estudios únicos con autorreporte, que no se usan.
  A3. S3 (comprensión verificada en entrevista) ≈ entrevista estructurada.
  A4. Las validez de empleados en general se generalizan a desarrolladores junior de backend.
  A5. Las correlaciones S1–S2 y S1–S3 no tienen estimación publicada en las fuentes consultadas;
      se sortean en [0.18, 0.45], el rango de correlaciones entre métodos de la matriz de Berry et al.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nomos.scoring.literature_weights import (
    monte_carlo_weights,
    normalize,
    r_squared,
    relative_weights,
    standardized_betas,
)
from nomos.scoring.weight_comparison import SIGNALS

# Sackett et al. (2022), Tabla 1 reproducida en Sackett, Zhang, Berry y Lievens (2023), Industrial and
# Organizational Psychology 16(3): validez operacional ρ, SD de ρ y valor crítico inferior del 80 %.
VALIDEZ = {
    "S1": {"predictor": "Work sample tests", "rho": 0.33, "sd": 0.09, "cred80_inferior": 0.21},
    "S2": {"predictor": "SJT (behavioral tendency)", "rho": 0.26, "sd": 0.12, "cred80_inferior": 0.11},
    "S3": {"predictor": "Employment interviews (structured)", "rho": 0.42, "sd": 0.19, "cred80_inferior": 0.18},
}
# Berry et al., matriz actualizada (Tabla 1): SI–SJT = .45 (SD .10). Las demás parejas no tienen estimación.
R_S2_S3 = {"media": 0.45, "sd": 0.10}
R_DESCONOCIDA = (0.18, 0.45)  # SI–GMA .18, SJT–GMA .29, SI–SJT .45, biodata–SI .21 en la misma matriz


def _matrices(r12: float, r13: float, r23: float) -> np.ndarray:
    return np.array([[1, r12, r13], [r12, 1, r23], [r13, r23, 1.0]])


def correr(draws: int = 20000, seed: int = 0) -> dict:
    rho = np.array([VALIDEZ[s]["rho"] for s in SIGNALS])
    sd = np.array([VALIDEZ[s]["sd"] for s in SIGNALS])
    medio = sum(R_DESCONOCIDA) / 2
    rxx = _matrices(medio, medio, R_S2_S3["media"])

    nan = np.full((3, 3), np.nan)
    low, high, mean, rsd = nan.copy(), nan.copy(), nan.copy(), nan.copy()
    for (i, j), (a, b) in {(0, 1): R_DESCONOCIDA, (0, 2): R_DESCONOCIDA, (1, 2): (0.0, 0.0)}.items():
        low[i, j], high[i, j] = a, b
    mean[1, 2], rsd[1, 2] = R_S2_S3["media"], R_S2_S3["sd"]

    def mc(method: str, rho_mean=rho) -> dict:
        r = monte_carlo_weights(rho_mean, sd, low, high, mean, rsd, method=method, draws=draws, seed=seed)
        mid = np.array(r.median)
        return {
            "pesos": dict(zip(SIGNALS, (mid / mid.sum()).tolist(), strict=True)),
            "mediana_sin_renormalizar": dict(zip(SIGNALS, r.median, strict=True)),
            "intervalo90": {s: [lo, hi] for s, lo, hi in zip(SIGNALS, r.low, r.high, strict=True)},
            "sorteos_usados": r.draws_used,
            "sorteos_descartados": r.draws_rejected,
        }

    rng = np.random.default_rng(seed)
    sorteos = np.clip(rng.normal(rho, sd, size=(draws, 3)), 0.01, 0.9)
    prop = sorteos / sorteos.sum(axis=1, keepdims=True)
    proporcional_mc = {
        "pesos": dict(zip(SIGNALS, normalize(rho), strict=True)),
        "intervalo90": {
            s: [float(np.quantile(prop[:, j], 0.05)), float(np.quantile(prop[:, j], 0.95))]
            for j, s in enumerate(SIGNALS)
        },
    }

    sensibilidad_s2 = {}
    for v in (0.15, 0.26, 0.35):
        alt = rho.copy()
        alt[1] = v
        sensibilidad_s2[f"rho_S2={v}"] = mc("relative", alt)["pesos"]

    return {
        "ADVERTENCIA": (
            "Pesos de predicción derivados de la literatura bajo los supuestos A1–A5; no usan datos de "
            "candidatos de Nomos ni opinión de expertos. Congelar en OSF solo después de validarlos."
        ),
        "validez_usada": VALIDEZ,
        "correlacion_S2_S3": R_S2_S3,
        "correlacion_S1_S2_y_S1_S3_rango": R_DESCONOCIDA,
        "punto_central": {
            "R2": r_squared(rxx, rho),
            "proporcional_a_la_validez": dict(zip(SIGNALS, normalize(rho), strict=True)),
            "regresion_beta": dict(zip(SIGNALS, standardized_betas(rxx, rho).tolist(), strict=True)),
            "regresion_beta_normalizada": dict(zip(SIGNALS, normalize(standardized_betas(rxx, rho)), strict=True)),
            "pesos_relativos": dict(zip(SIGNALS, normalize(relative_weights(rxx, rho)), strict=True)),
        },
        "monte_carlo_proporcional_a_la_validez": proporcional_mc,
        "monte_carlo_pesos_relativos": mc("relative"),
        "monte_carlo_regresion": mc("beta"),
        "sensibilidad_a_la_validez_de_S2": sensibilidad_s2,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--draws", type=int, default=20000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--salida", type=Path, help="carpeta donde guardar resultados.json")
    args = p.parse_args()
    reporte = correr(args.draws, args.seed)
    text = json.dumps(reporte, ensure_ascii=False, indent=2)
    if args.salida:
        args.salida.mkdir(parents=True, exist_ok=True)
        (args.salida / "resultados.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
