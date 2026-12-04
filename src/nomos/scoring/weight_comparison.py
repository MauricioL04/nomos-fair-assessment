"""Compara dos vectores de pesos (p. ej. AHP de expertos vs CRITIC) sobre los mismos candidatos.

Sin scipy: Kendall τ-b y Spearman se calculan con numpy. Es descriptivo; no decide cuál usar.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from nomos.scoring.weights import validate_weights

SIGNALS = ("S1", "S2", "S3")


def weighted_scores(matrix: np.ndarray | list[list[float]], weights: Sequence[float]) -> np.ndarray:
    m = np.asarray(matrix, dtype=float)
    validate_weights(weights)
    if m.ndim != 2 or m.shape[1] != len(weights):
        raise ValueError("La matriz debe tener una columna por peso")
    return m @ np.asarray(weights, dtype=float)


def _rank(values: np.ndarray) -> np.ndarray:
    """Rangos 1..n con promedio en empates."""
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values))
    sorted_vals = values[order]
    i = 0
    while i < len(values):
        j = i
        while j + 1 < len(values) and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def spearman_rho(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = _rank(np.asarray(a, float)), _rank(np.asarray(b, float))
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def kendall_tau_b(a: np.ndarray, b: np.ndarray) -> float:
    """τ-b con corrección por empates; O(n²), suficiente para muestras de cientos de candidatos."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape or a.ndim != 1 or len(a) < 2:
        raise ValueError("Se esperan dos vectores 1-D de igual largo (≥ 2)")
    da = np.sign(a[:, None] - a[None, :])
    db = np.sign(b[:, None] - b[None, :])
    iu = np.triu_indices(len(a), k=1)
    da, db = da[iu], db[iu]
    n1, n2 = float((da != 0).sum()), float((db != 0).sum())
    denom = np.sqrt(n1 * n2)
    if denom == 0:
        return float("nan")
    return float((da * db).sum()) / float(denom)


def top_k_overlap(a: np.ndarray, b: np.ndarray, k: int) -> float:
    """Fracción de coincidencia entre los k mejores de cada puntaje (empates por orden de índice)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if not 1 <= k <= len(a):
        raise ValueError("k debe estar entre 1 y el número de candidatos")
    top_a = set(np.argsort(-a, kind="mergesort")[:k].tolist())
    top_b = set(np.argsort(-b, kind="mergesort")[:k].tolist())
    return len(top_a & top_b) / k


def compare_weightings(
    matrix: np.ndarray | list[list[float]],
    weights_a: Sequence[float],
    weights_b: Sequence[float],
    k: int | None = None,
    etiquetas: Sequence[str] = SIGNALS,
) -> dict:
    """Aplica ambos vectores a los mismos candidatos y resume cuánto difieren."""
    m = np.asarray(matrix, dtype=float)
    score_a, score_b = weighted_scores(m, weights_a), weighted_scores(m, weights_b)
    k = k or max(1, round(0.2 * len(m)))
    diff = np.asarray(weights_b) - np.asarray(weights_a)
    return {
        "n_candidatos": len(m),
        "pesos_a": dict(zip(etiquetas, map(float, weights_a), strict=True)),
        "pesos_b": dict(zip(etiquetas, map(float, weights_b), strict=True)),
        "diferencia_b_menos_a": dict(zip(etiquetas, map(float, diff), strict=True)),
        "distancia_l1": float(np.abs(diff).sum()),
        "kendall_tau_b": kendall_tau_b(score_a, score_b),
        "spearman_rho": spearman_rho(score_a, score_b),
        "top_k": k,
        "top_k_solapamiento": top_k_overlap(score_a, score_b, k),
    }
