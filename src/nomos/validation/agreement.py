"""Acuerdo entre dos evaluadores: QWK ordinal e ICC(2,1) absoluto, sin API."""

from collections.abc import Sequence

import numpy as np


def _pairs(expected: Sequence[float], observed: Sequence[float]) -> np.ndarray:
    a, b = np.asarray(expected), np.asarray(observed)
    if a.ndim != 1 or b.ndim != 1 or len(a) != len(b) or len(a) == 0:
        raise ValueError("Se necesitan dos vectores no vacíos de igual longitud")
    values = np.column_stack((a, b)).astype(float)
    if not np.all(np.isfinite(values)):
        raise ValueError("Las calificaciones deben ser finitas")
    return values


def quadratic_weighted_kappa(
    expected: Sequence[int], observed: Sequence[int], *, n_levels: int = 4,
) -> float | None:
    """1 − desacuerdo cuadrático observado/esperado por marginales independientes.

    Usa las cuatro categorías fijas 0–3, incluso si alguna no está observada.
    Devuelve None cuando ambas series son constantes e idénticas (0/0).
    """
    pairs = _pairs(expected, observed)
    if (n_levels < 2 or any(isinstance(v, (bool, np.bool_)) for v in (*expected, *observed))
            or np.any(pairs != np.floor(pairs)) or np.any((pairs < 0) | (pairs >= n_levels))):
        raise ValueError("Se requieren niveles enteros dentro de la escala ordinal")
    a, b = pairs.astype(int).T
    confusion = np.zeros((n_levels, n_levels), dtype=float)
    np.add.at(confusion, (a, b), 1)
    expected_counts = np.outer(confusion.sum(axis=1), confusion.sum(axis=0)) / len(a)
    # La división por (n_levels−1)^2 se cancela en el cociente.
    weights = (np.arange(n_levels)[:, None] - np.arange(n_levels)[None, :]) ** 2
    denominator = float(np.sum(weights * expected_counts))
    return 1 - float(np.sum(weights * confusion)) / denominator if denominator else None


def icc_2_1(expected: Sequence[float], observed: Sequence[float]) -> float | None:
    """ICC(2,1): ANOVA de dos vías, evaluadores aleatorios, acuerdo absoluto individual.

    Se usan los niveles continuos del juez antes del redondeo ordinal. None si
    hay menos de dos respuestas o si el denominador de la fórmula es cero.
    """
    values = _pairs(expected, observed)
    n, k = values.shape
    if n < 2:
        return None
    grand = values.mean()
    row, col = values.mean(axis=1), values.mean(axis=0)
    ms_rows = k * np.sum((row - grand) ** 2) / (n - 1)
    ms_cols = n * np.sum((col - grand) ** 2) / (k - 1)
    residual = values - row[:, None] - col[None, :] + grand
    ms_error = np.sum(residual ** 2) / ((n - 1) * (k - 1))
    denominator = ms_rows + (k - 1) * ms_error + k * (ms_cols - ms_error) / n
    return float((ms_rows - ms_error) / denominator) if denominator else None
