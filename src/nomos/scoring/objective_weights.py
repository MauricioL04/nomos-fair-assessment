"""Pesos objetivos de S1, S2 y S3 calculados desde los datos (sin juicio de expertos).

Complementan a AHP (ahp.py): AHP mide la importancia que le da un panel; estos métodos miden
cuánta información aporta cada señal en una muestra de candidatos. No miden validez: una señal
ruidosa pero muy dispersa puede recibir más peso.

Entrada: matriz candidatos × señales (columnas S1, S2, S3), todas "más es mejor".
Los pesos por fiabilidad (reliability_weights) además necesitan mediciones repetidas: filas
agrupadas por sujeto (varias sesiones o varias llamadas del juez al mismo sujeto).
Los pesos dependen de la muestra: calcularlos una vez sobre una muestra de calibración y
congelarlos antes de usar datos reales; no recalcularlos por cohorte.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MIN_CANDIDATOS = 3  # con 2 filas toda correlación vale ±1 y CRITIC no informa nada


@dataclass(frozen=True)
class BootstrapResult:
    weights: tuple[float, ...]  # sobre la muestra completa
    ci_low: tuple[float, ...]
    ci_high: tuple[float, ...]
    replicas: int


def _validate(matrix: np.ndarray | list[list[float]]) -> np.ndarray:
    m = np.asarray(matrix, dtype=float)
    if m.ndim != 2 or m.shape[1] < 2:
        raise ValueError("Se espera una matriz candidatos × señales con al menos 2 señales")
    if m.shape[0] < MIN_CANDIDATOS:
        raise ValueError(f"Se necesitan al menos {MIN_CANDIDATOS} candidatos")
    if not np.all(np.isfinite(m)):
        raise ValueError("La matriz no puede tener valores faltantes ni infinitos")
    return m


def _minmax(m: np.ndarray) -> np.ndarray:
    """Normaliza cada columna a [0, 1]; una columna constante queda en 0."""
    lo, hi = m.min(axis=0), m.max(axis=0)
    span = np.where(hi > lo, hi - lo, 1.0)
    return (m - lo) / span


def critic_weights(matrix: np.ndarray | list[list[float]], normalize: bool = True) -> tuple[float, ...]:
    """CRITIC (Diakoulaki et al., 1995): C_j = σ_j · Σ_k (1 − r_jk); w_j = C_j / ΣC.

    Pesa más la señal que discrimina (σ alta) y que no repite a las demás (r baja).
    Una señal constante recibe peso 0.
    """
    m = _validate(matrix)
    x = _minmax(m) if normalize else m
    sigma = x.std(axis=0, ddof=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.corrcoef(x, rowvar=False)
    r = np.nan_to_num(r, nan=0.0)  # columna constante: sin correlación definida
    info = sigma * (1.0 - r).sum(axis=1)
    total = info.sum()
    if total <= 0:
        raise ValueError("Ninguna señal discrimina entre candidatos: no hay pesos CRITIC")
    return tuple(float(v) for v in info / total)


def entropy_weights(matrix: np.ndarray | list[list[float]]) -> tuple[float, ...]:
    """Entropía de Shannon: w_j ∝ 1 − e_j, con e_j = −(1/ln n) Σ p_ij ln p_ij.

    Una señal que reparte a los candidatos por igual (alta entropía) pesa poco.
    """
    m = _validate(matrix)
    x = _minmax(m)
    col_sum = x.sum(axis=0)
    p = np.divide(x, col_sum, out=np.zeros_like(x), where=col_sum > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        plogp = np.where(p > 0, p * np.log(p), 0.0)
    e = -plogp.sum(axis=0) / np.log(m.shape[0])
    d = np.where(col_sum > 0, 1.0 - e, 0.0)
    total = d.sum()
    if total <= 0:
        raise ValueError("Ninguna señal discrimina entre candidatos: no hay pesos de entropía")
    return tuple(float(v) for v in d / total)


def bootstrap_weights(
    matrix: np.ndarray | list[list[float]],
    method=critic_weights,
    replicas: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> BootstrapResult:
    """Intervalo percentil por bootstrap sobre candidatos (remuestreo con reemplazo).

    Las réplicas degeneradas (p. ej. sin variación en ninguna señal) se descartan.
    """
    m = _validate(matrix)
    if replicas < 1:
        raise ValueError("replicas debe ser positivo")
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(replicas):
        sample = m[rng.integers(0, len(m), len(m))]
        try:
            draws.append(method(sample))
        except ValueError:
            continue
    if not draws:
        raise ValueError("Ninguna réplica bootstrap produjo pesos")
    arr = np.asarray(draws)
    return BootstrapResult(
        weights=method(m),
        ci_low=tuple(float(v) for v in np.quantile(arr, alpha / 2, axis=0)),
        ci_high=tuple(float(v) for v in np.quantile(arr, 1 - alpha / 2, axis=0)),
        replicas=len(draws),
    )


ICC_MAX = 0.999  # evita la división por cero cuando una señal no tiene ruido observable


def icc1(values: np.ndarray | list[float], groups: np.ndarray | list, clip: bool = True) -> float:
    """ICC(1,1) de un factor (Shrout & Fleiss): proporción de varianza que es diferencia estable entre sujetos.

    `groups` identifica al sujeto de cada medición. Admite grupos de distinto tamaño.
    Con clip=True el resultado queda en [0, ICC_MAX]; un valor negativo significa que la señal
    no separa sujetos mejor que su propio ruido.
    """
    x = np.asarray(values, dtype=float)
    g = np.asarray(groups)
    if x.ndim != 1 or x.shape != g.shape or not np.all(np.isfinite(x)):
        raise ValueError("values y groups deben ser vectores 1-D del mismo largo y sin faltantes")
    labels, inverse = np.unique(g, return_inverse=True)
    n_groups, n = len(labels), len(x)
    if n_groups < 2 or n <= n_groups:
        raise ValueError("Se necesitan al menos 2 sujetos y más de una medición por sujeto")
    sizes = np.bincount(inverse)
    means = np.bincount(inverse, weights=x) / sizes
    grand = x.mean()
    ms_between = float((sizes * (means - grand) ** 2).sum() / (n_groups - 1))
    ms_within = float(((x - means[inverse]) ** 2).sum() / (n - n_groups))
    k0 = (n - (sizes**2).sum() / n) / (n_groups - 1)
    denom = ms_between + (k0 - 1) * ms_within
    if denom <= 0:
        raise ValueError("La señal no varía: no hay fiabilidad que estimar")
    icc = (ms_between - ms_within) / denom
    return float(min(max(icc, 0.0), ICC_MAX)) if clip else float(icc)


def reliability_weights(
    matrix: np.ndarray | list[list[float]], groups: np.ndarray | list, mode: str = "snr"
) -> tuple[float, ...]:
    """Pesos por fiabilidad de cada señal; no miden importancia, solo cuánto ruido tiene la medición.

    mode="snr": w_j ∝ ρ_j / (1 − ρ_j), relación señal-ruido (la ponderación óptima para
    combinar mediciones paralelas de una misma cantidad). mode="icc": w_j ∝ ρ_j.
    Una señal con ρ = 0 recibe peso 0.
    """
    m = _validate(matrix)
    if mode not in ("snr", "icc"):
        raise ValueError("mode debe ser 'snr' o 'icc'")
    rho = np.array([icc1(m[:, j], groups) for j in range(m.shape[1])])
    raw = rho / (1.0 - rho) if mode == "snr" else rho
    total = raw.sum()
    if total <= 0:
        raise ValueError("Ninguna señal separa sujetos: no hay pesos por fiabilidad")
    return tuple(float(v) for v in raw / total)


def bootstrap_reliability_weights(
    matrix: np.ndarray | list[list[float]],
    groups: np.ndarray | list,
    mode: str = "snr",
    replicas: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> BootstrapResult:
    """Bootstrap estratificado: dentro de cada sujeto se remuestrean sus mediciones con reemplazo."""
    m = _validate(matrix)
    g = np.asarray(groups)
    if g.shape != (len(m),):
        raise ValueError("groups debe tener un elemento por fila")
    if replicas < 1:
        raise ValueError("replicas debe ser positivo")
    members = [np.flatnonzero(g == label) for label in np.unique(g)]
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(replicas):
        idx = np.concatenate([rng.choice(ix, size=len(ix), replace=True) for ix in members])
        try:
            draws.append(reliability_weights(m[idx], g[idx], mode))
        except ValueError:
            continue
    if not draws:
        raise ValueError("Ninguna réplica bootstrap produjo pesos")
    arr = np.asarray(draws)
    return BootstrapResult(
        weights=reliability_weights(m, g, mode),
        ci_low=tuple(float(v) for v in np.quantile(arr, alpha / 2, axis=0)),
        ci_high=tuple(float(v) for v in np.quantile(arr, 1 - alpha / 2, axis=0)),
        replicas=len(draws),
    )
