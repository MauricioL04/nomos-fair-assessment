"""Función de fusión (P1.26): P común = w1'·S1 + w3'·S3, con w1' = w1/(w1 + w3) y w3' = w3/(w1 + w3).

Vale para todos los candidatos, con IA o sin ella. S2 se califica si aplica (P1.15), pero no
entra en P: se informa aparte y no mueve el orden (docs/Plan_Arquitectura.md §2.6, ADR-P126).

Solo recibe las señales y los tres pesos AHP. Ningún dato del CV ni demográfico.
"""

from __future__ import annotations

from collections.abc import Sequence

from nomos.orchestrator.state import Signals
from nomos.scoring.weights import HierarchicalWeights, validate_weights

# Solo para probar el flujo durante el desarrollo; ningún resultado de la tesis los usa.
PROVISIONAL_WEIGHTS = (1 / 3, 1 / 3, 1 / 3)


def pesos_comunes(weights: Sequence[float] | HierarchicalWeights) -> tuple[float, float]:
    """(w1', w3') = (w1, w3) / (w1 + w3): los pesos de S1 y S3 en el P común."""
    if isinstance(weights, HierarchicalWeights):
        weights = weights.signals
    if len(weights) != 3:
        raise ValueError("Se esperan exactamente tres pesos (S1, S2, S3)")
    validate_weights(weights)
    w1, _, w3 = weights
    if w1 + w3 == 0:
        raise ValueError("No se puede renormalizar el P común: w1 + w3 = 0")
    return w1 / (w1 + w3), w3 / (w1 + w3)


def fuse(signals: Signals, weights: Sequence[float] | HierarchicalWeights) -> float:
    """La jerarquía se aplica al calificar los criterios; aquí se combinan S1 y S3."""
    w1, w3 = pesos_comunes(weights)
    return w1 * signals.s1 + w3 * signals.s3
