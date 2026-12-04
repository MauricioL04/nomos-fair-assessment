"""Pesos de S1, S2 y S3 a partir de una matriz meta-analítica publicada (sin panel de expertos).

Idea: cada señal se asocia con un predictor de selección cuya validez y correlaciones con los
otros están meta-analizadas. Con esa matriz se calculan pesos de regresión y pesos relativos
(análisis de dominancia, Johnson 2000), que es lo que hacen Berry et al. sobre la matriz
actualizada de Sackett et al. (2022). Los pesos relativos suman la varianza explicada R² y no son
negativos, así que no hay que recortar nada.

Esto da pesos de PREDICCIÓN de desempeño laboral, no de importancia. Toda la validez de las
señales depende de la analogía señal → predictor, que es un supuesto (ver experiments/pesos_literatura.py).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

PD_TOL = 1e-6


def _check(rxx: np.ndarray, rxy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rxx, rxy = np.asarray(rxx, float), np.asarray(rxy, float)
    p = len(rxy)
    if rxx.shape != (p, p) or not np.allclose(rxx, rxx.T) or not np.allclose(np.diag(rxx), 1.0):
        raise ValueError("rxx debe ser una matriz de correlaciones cuadrada, simétrica y con diagonal 1")
    if np.linalg.eigvalsh(rxx).min() <= PD_TOL:
        raise ValueError("rxx no es definida positiva: las correlaciones son incompatibles entre sí")
    return rxx, rxy


def standardized_betas(rxx: np.ndarray, rxy: np.ndarray) -> np.ndarray:
    """Coeficientes de regresión estandarizados β = Rxx⁻¹ · r_xy (pueden salir negativos)."""
    rxx, rxy = _check(rxx, rxy)
    return np.linalg.solve(rxx, rxy)


def r_squared(rxx: np.ndarray, rxy: np.ndarray) -> float:
    rxx, rxy = _check(rxx, rxy)
    return float(rxy @ np.linalg.solve(rxx, rxy))


def relative_weights(rxx: np.ndarray, rxy: np.ndarray) -> np.ndarray:
    """Pesos relativos de Johnson (2000): reparten R² entre predictores correlacionados, sin signos negativos."""
    rxx, rxy = _check(rxx, rxy)
    evals, vecs = np.linalg.eigh(rxx)
    lam = vecs @ np.diag(np.sqrt(evals)) @ vecs.T  # Rxx^(1/2): carga de cada predictor en variables ortogonales
    beta = np.linalg.solve(lam, rxy)
    return (lam**2) @ (beta**2)


def normalize(raw: np.ndarray) -> tuple[float, ...]:
    raw = np.asarray(raw, float)
    clipped = np.clip(raw, 0.0, None)
    if clipped.sum() <= 0:
        raise ValueError("No hay pesos positivos que normalizar")
    return tuple(float(v) for v in clipped / clipped.sum())


@dataclass(frozen=True)
class MonteCarloResult:
    median: tuple[float, ...]
    low: tuple[float, ...]
    high: tuple[float, ...]
    draws_used: int
    draws_rejected: int


def monte_carlo_weights(
    rho_mean: np.ndarray,
    rho_sd: np.ndarray,
    r_low: np.ndarray,
    r_high: np.ndarray,
    r_mean: np.ndarray | None = None,
    r_sd: np.ndarray | None = None,
    method: str = "relative",
    draws: int = 20000,
    interval: float = 0.90,
    seed: int = 0,
) -> MonteCarloResult:
    """Propaga la incertidumbre: validez ρ_j ~ N(media, SD de ρ) y cada correlación entre predictores
    ~ Uniforme(bajo, alto), o N(media, SD) cuando hay estimación meta-analítica (`r_mean`, `r_sd`).

    r_low/r_high son matrices p×p simétricas (solo importa el triángulo superior).
    r_mean/r_sd, si se dan, tienen NaN donde la correlación no tiene estimación y se usa el intervalo.
    Los sorteos con matriz no definida positiva se descartan.
    """
    rho_mean, rho_sd = np.asarray(rho_mean, float), np.asarray(rho_sd, float)
    p = len(rho_mean)
    iu = np.triu_indices(p, k=1)
    lo, hi = np.asarray(r_low, float)[iu], np.asarray(r_high, float)[iu]
    mean = np.asarray(r_mean, float)[iu] if r_mean is not None else np.full(len(lo), np.nan)
    sd = np.asarray(r_sd, float)[iu] if r_sd is not None else np.full(len(lo), np.nan)
    if method not in ("relative", "beta"):
        raise ValueError("method debe ser 'relative' o 'beta'")
    rng = np.random.default_rng(seed)
    out, rejected = [], 0
    for _ in range(draws):
        rxy = np.clip(rng.normal(rho_mean, rho_sd), 0.01, 0.9)
        r = np.where(np.isnan(mean), rng.uniform(lo, hi), np.clip(rng.normal(mean, np.nan_to_num(sd)), -0.9, 0.9))
        rxx = np.eye(p)
        rxx[iu] = r
        rxx = rxx + rxx.T - np.eye(p)
        try:
            raw = relative_weights(rxx, rxy) if method == "relative" else standardized_betas(rxx, rxy)
            out.append(normalize(raw))
        except ValueError:
            rejected += 1
    if not out:
        raise ValueError("Ningún sorteo produjo una matriz válida")
    arr = np.asarray(out)
    q = (1 - interval) / 2
    return MonteCarloResult(
        median=tuple(float(v) for v in np.median(arr, axis=0)),
        low=tuple(float(v) for v in np.quantile(arr, q, axis=0)),
        high=tuple(float(v) for v in np.quantile(arr, 1 - q, axis=0)),
        draws_used=len(arr),
        draws_rejected=rejected,
    )
