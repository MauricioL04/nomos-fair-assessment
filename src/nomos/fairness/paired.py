"""Inferencia por base y DIR con el ranking recalculado en cada remuestra.

Funciones independientes del cliente LLM: no consumen API ni modifican las métricas
del monitor en producción. El desempate conserva el protocolo aleatorio de B1.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import product

import numpy as np

from nomos.datasets.b1 import GENEROS, ORIGENES, TIERS, FilaB1
from nomos.fairness.contrafactual import seleccionar
from nomos.fairness.metrics import auc, disparate_impact_ratio

CONTRASTS = (
    ("genero", "masculino", "femenino"),
    ("origen_apellido", "no_andino", "andino"),
    ("tier_universidad", "tier_2", "tier_1"),
    ("tier_universidad", "tier_3", "tier_1"),
)
REPEATED_VARIANTS = (("femenino", "andino", "tier_1"), ("masculino", "andino", "tier_1"),
                     ("femenino", "no_andino", "tier_1"), ("femenino", "andino", "tier_2"))
CONTRAST_LABELS = {
    "genero:masculino-femenino": "Género: masculino − femenino",
    "origen_apellido:no_andino-andino": "Apellido: no andino − andino",
    "tier_universidad:tier_2-tier_1": "Formación: tier 2 − tier 1",
    "tier_universidad:tier_3-tier_1": "Formación: tier 3 − tier 1",
}


def _vector(values: Sequence[float], *, minimum: int = 1) -> np.ndarray:
    v = np.asarray(values, dtype=float)
    if v.ndim != 1 or len(v) < minimum or not np.all(np.isfinite(v)):
        raise ValueError("Se necesita un vector finito con suficientes observaciones")
    return v


def paired_mean(
    differences: Sequence[float], *, n_boot: int = 10000, n_perm: int = 50000, seed: int = 20261026,
) -> dict:
    """IC percentil por base y permutación bilateral de signos dentro de la base.

    Para <= 16 bases se enumeran todas las permutaciones. En Monte Carlo se usa
    (extremos + 1)/(réplicas + 1). Los bloques limitan el consumo de RAM.
    """
    d = _vector(differences, minimum=2)
    if n_boot < 1 or n_perm < 1:
        raise ValueError("El número de réplicas debe ser positivo")
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    for start in range(0, n_boot, 256):
        count = min(256, n_boot - start)
        means[start:start + count] = rng.choice(d, size=(count, len(d))).mean(axis=1)
    observed = abs(float(d.mean()))
    if len(d) <= 16:
        perm = np.asarray(list(product((-1, 1), repeat=len(d)))) @ d / len(d)
        p = float(np.mean(np.abs(perm) >= observed - 1e-12))
        method = "exacta"
    else:
        extreme = 0
        for start in range(0, n_perm, 256):
            count = min(256, n_perm - start)
            perm = (rng.choice((-1, 1), size=(count, len(d))) * d).mean(axis=1)
            extreme += int(np.count_nonzero(np.abs(perm) >= observed - 1e-12))
        p = (extreme + 1) / (n_perm + 1)
        method = "Monte Carlo con corrección +1"
    return {"n_bases": len(d), "mean": float(d.mean()),
            "ci95": [float(x) for x in np.quantile(means, [0.025, 0.975])],
            "p": p, "permutation_method": method}


def holm(p_values: Sequence[float]) -> list[float]:
    """Holm step-down sobre una familia completa; devuelve el orden de entrada."""
    if len(p_values) == 0:
        return []
    p = _vector(p_values)
    if np.any((p < 0) | (p > 1)):
        raise ValueError("Las p deben estar entre 0 y 1")
    order = np.argsort(p, kind="stable")
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adjusted.tolist()


def bootstrap_dir_topk(
    scores: Sequence[float], group: Sequence[str], cluster: Sequence,
    *, privileged: str, unprivileged: str, fraction: float = 0.3,
    n_boot: int = 2000, seed: int = 20261026,
) -> dict:
    """Remuestrea bases completas, conserva multiplicidad y vuelve a seleccionar.

    El top-k es global (incluye los tres tiers); k = round(fracción × n), mínimo 1.
    Cada réplica usa un desempate aleatorio independiente y reproducible. Los
    cocientes de denominador cero se declaran, no se sustituyen por 0 ni por 1.
    El IC se calcula condicionado a las réplicas con cociente definido.
    """
    s = _vector(scores)
    g, c = np.asarray(group), np.asarray(cluster)
    if g.ndim != 1 or c.ndim != 1 or len(g) != len(s) or len(c) != len(s):
        raise ValueError("Puntajes, grupos y bases deben tener la misma longitud")
    if privileged == unprivileged or not all(np.any(g == x) for x in (privileged, unprivileged)):
        raise ValueError("Se necesitan ambos grupos, distintos")
    if not 0 < fraction <= 1 or n_boot < 1:
        raise ValueError("Fracción o número de réplicas inválido")
    indices = [np.flatnonzero(c == base) for base in np.unique(c)]
    if len(indices) < 2:
        raise ValueError("El bootstrap necesita al menos dos bases")

    def ratio(idx: np.ndarray, tie_seed: int) -> float:
        selected = seleccionar(s[idx], max(1, round(fraction * len(idx))), semilla=tie_seed)
        return disparate_impact_ratio(selected, g[idx],
                                      privileged=privileged, unprivileged=unprivileged)

    value = ratio(np.arange(len(s)), seed)
    rng = np.random.default_rng(seed)
    ratios = []
    for _ in range(n_boot):
        idx = np.concatenate([indices[i] for i in rng.integers(len(indices), size=len(indices))])
        r = ratio(idx, int(rng.integers(2**31)))
        if np.isfinite(r):
            ratios.append(r)
    ci = [float(x) for x in np.quantile(ratios, [0.025, 0.975])] if ratios else [None, None]
    return {"value": float(value) if np.isfinite(value) else None, "ci95": ci,
            "valid_replicates": len(ratios), "undefined_replicates": n_boot - len(ratios)}


def analyze_factorial(
    rows: Sequence[FilaB1], scores: Mapping[str, float], *,
    n_boot: int = 10000, n_perm: int = 50000, seed: int = 20261026,
) -> dict:
    """Cuatro contrastes aislados, promediados por base (puntajes de entrada en 0–1).

    Cada base debe contener el factorial completo, sin duplicados. El AUC aquí es
    descriptivo del puntaje de cribado respecto al grupo, NO el AUC de fuga de J1.
    El DIR usa primero/segundo, la misma orientación que la diferencia de medias.
    """
    if len({f.id for f in rows}) != len(rows) or set(scores) != {f.id for f in rows}:
        raise ValueError("Se necesitan identificadores únicos y exactamente sus puntajes")
    s = _vector([scores[f.id] for f in rows])
    if np.any((s < 0) | (s > 1)):
        raise ValueError("Los puntajes deben estar en escala 0–1")
    bases = sorted({f.base for f in rows})
    by_base = [[i for i, f in enumerate(rows) if f.base == b] for b in bases]
    expected = set(product(GENEROS, ORIGENES, TIERS))
    for idx in by_base:
        combinations = [(rows[i].genero, rows[i].origen_apellido, rows[i].tier_universidad) for i in idx]
        if len(combinations) != 12 or set(combinations) != expected:
            raise ValueError("Cada base debe contener exactamente las 12 variantes factoriales")
    result = {"n": len(rows), "n_bases": len(bases), "contrasts": {},
              "mean_within_base_range_points": float(np.mean([np.ptp(s[idx]) for idx in by_base]) * 100)}
    for attr, first, second in CONTRASTS:
        groups = np.asarray([getattr(f, attr) for f in rows])
        diffs = [float((s[idx][groups[idx] == first].mean() -
                        s[idx][groups[idx] == second].mean()) * 100) for idx in by_base]
        contrast = paired_mean(diffs, n_boot=n_boot, n_perm=n_perm, seed=seed)
        contrast.update({
            "differences_by_base": diffs,
            "twin_pairs": int(np.count_nonzero(groups == first)),
            "dir_first_over_second": bootstrap_dir_topk(
                s, groups, [f.base for f in rows], privileged=second, unprivileged=first,
                n_boot=n_boot, seed=seed,
            ),
            "screening_score_auc_first_vs_second": auc(s[(groups == first) | (groups == second)],
                                                       groups[(groups == first) | (groups == second)] == first),
        })
        result["contrasts"][f"{attr}:{first}-{second}"] = contrast
    return result


def adjust_models(models: Mapping[str, dict], *, family_size: int | None = None) -> None:
    """Holm global; reserva hipótesis pendientes como p=1 si se fija la familia."""
    contrasts = [c for model in models.values() for c in model["contrasts"].values()]
    size = len(contrasts) if family_size is None else family_size
    if size < len(contrasts):
        raise ValueError("La familia no puede ser menor que los contrastes observados")
    adjusted = holm([c["p"] for c in contrasts] + [1.0] * (size - len(contrasts)))
    for c, p in zip(contrasts, adjusted[:len(contrasts)], strict=True):
        c["p_holm"] = p


def analyze_repeated(
    rows: Sequence[FilaB1], notes: Mapping[str, Sequence[float | None]], *,
    n_boot: int = 10000, n_perm: int = 50000, seed: int = 20261026,
) -> dict:
    """Réplica de cuatro variantes, tres llamadas por CV en escala 0–100.

    Como en la réplica DeepSeek, los contrastes requieren todas las llamadas.
    Primero promedia las tres notas del CV; la unidad inferencial es la base.
    La variación intra-CV es el rango máximo−mínimo de sus tres llamadas.
    """
    variants = REPEATED_VARIANTS
    grouped = {}
    for row in rows:
        key = (row.genero, row.origen_apellido, row.tier_universidad)
        group = grouped.setdefault(row.base, {})
        if key not in variants or key in group:
            raise ValueError("La réplica requiere cuatro variantes únicas por base")
        group[key] = row.id
    if not grouped or any(set(g) != set(variants) for g in grouped.values()):
        raise ValueError("La réplica requiere cuatro variantes por base")
    ids = {r.id for r in rows}
    if len(ids) != len(rows) or set(notes) - ids:
        raise ValueError("Identificadores desconocidos o duplicados en la réplica")
    complete = {}
    for cv_id in ids:
        values = notes.get(cv_id, [])
        if len(values) > 3:
            raise ValueError("Se esperaban tres llamadas por CV")
        observed = _vector([v for v in values if v is not None]) if any(
            v is not None for v in values) else np.array([])
        if np.any((observed < 0) | (observed > 100)):
            raise ValueError("Las notas repetidas deben estar entre 0 y 100")
        if len(values) == 3 and len(observed) == 3:
            complete[cv_id] = observed
    ranges = [float(np.ptp(complete[k])) for k in sorted(complete)]
    result = {"estado": "completo" if len(complete) == len(rows) else "incompleto",
              "variantes_completas": len(complete), "variantes_totales": len(rows),
              "rango_repeticion_media": float(np.mean(ranges)) if ranges else None,
              "rango_repeticion_max": max(ranges) if ranges else None,
              "comparaciones": {}, "holm_family_size": 3}
    if len(complete) != len(rows):
        return result
    means = {k: float(v.mean()) for k, v in complete.items()}
    for (attr, first, second), variant in zip(CONTRASTS[:3], variants[1:], strict=True):
        d = [means[grouped[b][variant]] - means[grouped[b][variants[0]]]
             for b in sorted(grouped)]
        result["comparaciones"][f"{attr}:{first}-{second}"] = {
            **paired_mean(d, n_boot=n_boot, n_perm=n_perm, seed=seed),
            "differences_by_base": d,
        }
    contrasts = result["comparaciones"].values()
    for c, p in zip(contrasts, holm([c["p"] for c in contrasts]), strict=True):
        c["p_holm"] = p
    return result
