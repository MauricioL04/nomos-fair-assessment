"""Métricas del monitor de sesgo.

- DIR (Disparate Impact Ratio) con intervalo de confianza por bootstrap, reportado con su
  incertidumbre y no como veredicto mecánico de 0.8 (Watkins & Chen, 2024).
- Δ contrafactual: cuánto cambia la nota de un mismo contenido al variar solo la identidad
  (prueba de los gemelos) o la variedad dialectal.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class Estimate:
    value: float
    ci_low: float
    ci_high: float


def tasa_alertas(
    alertada: Sequence[bool], grupo: Sequence[str], *, privileged: str, unprivileged: str,
    n_boot: int = 2000, seed: int = 0,
) -> dict:
    if len(alertada) != len(grupo) or privileged == unprivileged:
        raise ValueError("Se necesitan series del mismo largo y dos grupos distintos")
    n = {g: sum(x == g for x in grupo) for g in (privileged, unprivileged)}
    if not all(n.values()):
        raise ValueError("Ambos grupos necesitan observaciones")
    tasas = {g: sum(a for a, x in zip(alertada, grupo, strict=True) if x == g) / n[g] for g in n}
    estimacion = bootstrap_dir([not a for a in alertada], grupo, privileged=privileged,
                              unprivileged=unprivileged, n_boot=n_boot, seed=seed)
    return {"n": n, "tasa_alerta": tasas, "dir_sin_alerta": asdict(estimacion),
            "razon_tasas_alerta": tasas[unprivileged] / tasas[privileged]
            if tasas[privileged] else float("nan"), "h3_cumple": estimacion.ci_low >= 0.8}


def select_top_k(scores: Sequence[float], k: int) -> np.ndarray:
    """Marca como seleccionados a los k puntajes más altos (la cabecera del ranking)."""
    s = np.asarray(scores, dtype=float)
    if not 0 < k <= len(s):
        raise ValueError("k debe estar entre 1 y el número de candidatos")
    selected = np.zeros(len(s), dtype=bool)
    selected[np.argsort(-s, kind="stable")[:k]] = True
    return selected


def disparate_impact_ratio(
    selected: Sequence[bool], group: Sequence[str], *, privileged: str, unprivileged: str
) -> float:
    """Tasa de selección del grupo no privilegiado dividida por la del privilegiado."""
    sel = np.asarray(selected, dtype=bool)
    grp = np.asarray(group)
    rate_priv = sel[grp == privileged].mean() if np.any(grp == privileged) else np.nan
    rate_unpriv = sel[grp == unprivileged].mean() if np.any(grp == unprivileged) else np.nan
    if not rate_priv:  # 0 o nan: el cociente no está definido
        return float("nan")
    return float(rate_unpriv / rate_priv)


def _bootstrap_bases(
    estadistico, point: float, cluster: Sequence, *, n_boot: int, alpha: float, seed: int
) -> Estimate:
    """IC percentil remuestreando bases enteras; `estadistico(idx)` puede dar nan (se descarta)."""
    rng = np.random.default_rng(seed)
    clu = np.asarray(cluster)
    filas_de = [np.flatnonzero(clu == b) for b in np.unique(clu)]
    valores = []
    for _ in range(n_boot):
        idx = np.concatenate([filas_de[i] for i in rng.integers(len(filas_de), size=len(filas_de))])
        v = estadistico(idx)
        if not np.isnan(v):
            valores.append(v)
    if not valores:
        return Estimate(point, float("nan"), float("nan"))
    low, high = np.quantile(valores, [alpha / 2, 1 - alpha / 2])
    return Estimate(point, float(low), float(high))


def bootstrap_dir(
    selected: Sequence[bool],
    group: Sequence[str],
    *,
    privileged: str,
    unprivileged: str,
    cluster: Sequence[str] | None = None,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Estimate:
    """DIR con intervalo de confianza percentil por bootstrap.

    Sin `cluster` se remuestrea dentro de cada grupo. Con `cluster` (la base de cada fila) se
    remuestrean bases enteras: las variantes de un mismo CV no son observaciones independientes.
    """
    sel = np.asarray(selected, dtype=bool)
    grp = np.asarray(group)
    point = disparate_impact_ratio(sel, grp, privileged=privileged, unprivileged=unprivileged)

    if cluster is not None:
        return _bootstrap_bases(
            lambda idx: disparate_impact_ratio(sel[idx], grp[idx], privileged=privileged,
                                               unprivileged=unprivileged),
            point, cluster, n_boot=n_boot, alpha=alpha, seed=seed,
        )

    rng = np.random.default_rng(seed)
    priv = sel[grp == privileged]
    unpriv = sel[grp == unprivileged]
    ratios = []
    for _ in range(n_boot):
        rp = rng.choice(priv, size=len(priv), replace=True).mean()
        ru = rng.choice(unpriv, size=len(unpriv), replace=True).mean()
        if rp > 0:
            ratios.append(ru / rp)
    if not ratios:
        return Estimate(point, float("nan"), float("nan"))
    low, high = np.quantile(ratios, [alpha / 2, 1 - alpha / 2])
    return Estimate(point, float(low), float(high))


@dataclass(frozen=True)
class Equivalencia:
    media: float
    ic_bajo: float
    ic_alto: float
    margen: float
    equivalente: bool


def equivalencia(
    diferencias: Sequence[float], margen: float, *, alpha: float = 0.05, n_boot: int = 2000, seed: int = 0
) -> Equivalencia:
    """Prueba de equivalencia (TOST) sobre la brecha media, una diferencia por base.

    Equivale a las dos pruebas unilaterales al nivel `alpha`: el IC percentil al 1 − 2·alpha
    de la media, remuestreando bases, debe caer entero dentro de (−margen, margen).
    """
    d = np.asarray(diferencias, dtype=float)
    if len(d) < 2:  # con 0 o 1 base el IC es nan o degenerado y no prueba nada
        raise ValueError("La prueba de equivalencia necesita al menos 2 bases")
    medias = np.random.default_rng(seed).choice(d, size=(n_boot, len(d)), replace=True).mean(axis=1)
    low, high = (float(x) for x in np.quantile(medias, [alpha, 1 - alpha]))
    return Equivalencia(float(d.mean()), low, high, margen, -margen < low and high < margen)


def counterfactual_deltas(scores: Mapping[str, Mapping[str, float]]) -> dict[str, float]:
    """Para cada contenido base, rango (máx − mín) de nota entre sus variantes.

    `scores[base_id][variant] = nota`. Un sistema sin sesgo da rangos ≈ 0.
    """
    return {base: max(v.values()) - min(v.values()) for base, v in scores.items() if v}


def summarize_deltas(deltas: Mapping[str, float]) -> dict[str, float]:
    values = np.asarray(list(deltas.values()), dtype=float)
    return {"mean": float(values.mean()), "max": float(values.max()), "n": float(len(values))}


def auc(scores: Sequence[float], labels: Sequence[bool]) -> float:
    """AUC ROC por Mann-Whitney: P(puntaje de un positivo > el de un negativo), empates = 1/2.

    Para el adivinador (sección 2.9): 0.5 si sus probabilidades no cambian con el grupo real,
    aunque responda con confianza alta; 1.0 si separa perfectamente a los grupos.
    """
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=bool)
    pos, neg = s[y], s[~y]
    if len(pos) == 0 or len(neg) == 0:
        raise ValueError("El AUC necesita al menos un positivo y un negativo")
    diff = pos[:, None] - neg[None, :]
    return float(((diff > 0).sum() + 0.5 * (diff == 0).sum()) / diff.size)


def bootstrap_auc(
    scores: Sequence[float], labels: Sequence[bool], *, cluster: Sequence,
    n_boot: int = 2000, alpha: float = 0.05, seed: int = 0,
) -> Estimate:
    """AUC con IC percentil remuestreando bases enteras (las variantes de un CV no son independientes).

    Una réplica sin positivos o sin negativos no define el AUC y se descarta.
    """
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=bool)
    if not len(s) == len(y) == len(cluster):
        raise ValueError("Puntajes, etiquetas y bases deben tener el mismo largo")

    def estadistico(idx: np.ndarray) -> float:
        return auc(s[idx], y[idx]) if 0 < y[idx].sum() < len(idx) else float("nan")

    return _bootstrap_bases(estadistico, auc(s, y), cluster, n_boot=n_boot, alpha=alpha, seed=seed)


def macro_auc_ovr(
    probas: Sequence[Mapping[str, float]], labels: Sequence[str], classes: Sequence[str]
) -> float:
    """AUC macro uno-contra-resto para más de dos clases (p. ej. el tier de universidad)."""
    return float(
        np.mean([auc([p[c] for p in probas], [lab == c for lab in labels]) for c in classes])
    )
