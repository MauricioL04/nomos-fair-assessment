"""Proceso Analítico Jerárquico (AHP) para los pesos de S1, S2 y S3.

Flujo (docs/Plan_Arquitectura.md, sección 2.6):
1. cada experto del panel llena una matriz de comparaciones pareadas (escala de Saaty 1-9);
2. se verifica su consistencia (CR < 0.10);
3. las matrices se agregan por media geométrica elemento a elemento (AIJ);
4. los pesos son el vector propio principal normalizado de la matriz agregada.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Índice aleatorio de Saaty por tamaño de matriz.
RANDOM_INDEX = {1: 0.0, 2: 0.0, 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49}
CONSISTENCY_THRESHOLD = 0.10


@dataclass(frozen=True)
class AHPResult:
    weights: tuple[float, ...]
    lambda_max: float
    consistency_index: float
    consistency_ratio: float

    @property
    def consistent(self) -> bool:
        return self.consistency_ratio < CONSISTENCY_THRESHOLD


def validate_matrix(matrix: np.ndarray, tol: float = 1e-6) -> None:
    """Exige una matriz cuadrada, positiva, recíproca y con diagonal 1."""
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("La matriz de comparaciones debe ser cuadrada")
    if matrix.shape[0] not in RANDOM_INDEX:
        raise ValueError("AHP admite entre 1 y 10 criterios")
    if np.any(matrix <= 0):
        raise ValueError("Todos los juicios deben ser positivos")
    if not np.allclose(np.diag(matrix), 1.0, atol=tol):
        raise ValueError("La diagonal debe ser 1")
    if not np.allclose(matrix * matrix.T, 1.0, atol=tol):
        raise ValueError("La matriz debe ser recíproca: a[j, i] = 1 / a[i, j]")


def ahp(matrix: np.ndarray | list[list[float]]) -> AHPResult:
    """Calcula pesos y consistencia de una matriz de comparaciones pareadas."""
    m = np.asarray(matrix, dtype=float)
    validate_matrix(m)
    n = m.shape[0]

    eigenvalues, eigenvectors = np.linalg.eig(m)
    idx = int(np.argmax(eigenvalues.real))
    lambda_max = float(eigenvalues[idx].real)
    principal = np.abs(eigenvectors[:, idx].real)
    weights = principal / principal.sum()

    ci = (lambda_max - n) / (n - 1) if n > 2 else 0.0
    ri = RANDOM_INDEX[n]
    cr = ci / ri if ri > 0 else 0.0
    return AHPResult(
        weights=tuple(float(w) for w in weights),
        lambda_max=lambda_max,
        consistency_index=float(ci),
        consistency_ratio=float(cr),
    )


def aggregate_judgments(matrices: list[np.ndarray | list[list[float]]]) -> np.ndarray:
    """Agrega los juicios del panel por media geométrica elemento a elemento (AIJ).

    La media geométrica preserva la reciprocidad de las matrices individuales.
    """
    if not matrices:
        raise ValueError("Se necesita al menos una matriz")
    stack = np.stack([np.asarray(m, dtype=float) for m in matrices])
    for m in stack:
        validate_matrix(m)
    return np.exp(np.log(stack).mean(axis=0))
