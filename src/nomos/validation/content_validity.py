"""V de Aiken e IC score de Penfield y Giacobbi (sin dependencias ni I/O).

Método citado en Merino-Soto y Livia-Segovia (2022), doi:10.6018/analesps.489431.
V = sum(r - lo) / [n * (hi - lo)]. Con N = n * (hi - lo), el IC es
(2*N*V + z² ± z*sqrt(4*N*V*(1-V) + z²)) / [2*(N+z²)].
No es un IC normal simétrico ni un bootstrap de los expertos.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from math import sqrt
from statistics import NormalDist


@dataclass(frozen=True)
class AikenResult:
    v: float
    ci_low: float
    ci_high: float
    n: int
    confidence: float


def aiken_v(
    ratings: Sequence[int], *, lo: int = 1, hi: int = 5, confidence: float = 0.95,
) -> AikenResult:
    """Un ítem evaluado por n expertos, con escala inclusiva lo..hi."""
    if (type(lo) is not int or type(hi) is not int or hi <= lo
            or not 0 < confidence < 1):
        raise ValueError("Escala o nivel de confianza inválido")
    if not ratings or any(type(r) is not int or not lo <= r <= hi for r in ratings):
        raise ValueError(f"Se requieren calificaciones enteras completas entre {lo} y {hi}")
    n = len(ratings)
    N = n * (hi - lo)
    v = sum(r - lo for r in ratings) / N
    z = NormalDist().inv_cdf((1 + confidence) / 2)
    center = 2 * N * v + z * z
    radius = z * sqrt(4 * N * v * (1 - v) + z * z)
    denominator = 2 * (N + z * z)
    return AikenResult(v, max(0, (center - radius) / denominator),
                       min(1, (center + radius) / denominator), n, confidence)
