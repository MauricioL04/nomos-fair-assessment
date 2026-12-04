"""IC 95 % del AUC del adivinador por bootstrap de bases (H1: IC dentro de 0.5 ± 0.05)."""

import numpy as np

from nomos.fairness.metrics import auc, bootstrap_auc


def test_bootstrap_auc_remuestrea_bases_y_no_filas():
    # Con 2 bases, cada réplica solo puede ser {A,A}, {A,B} o {B,B}: el IC cae en esos 3 valores.
    # Remuestrear filas daría AUC intermedios que no son ninguno de ellos.
    rng = np.random.default_rng(1)
    scores = rng.random(40)
    labels = np.tile([True, False], 20)
    bases = np.repeat(["A", "B"], 20)
    a, b = bases == "A", bases == "B"
    posibles = {auc(scores[a], labels[a]), auc(scores, labels), auc(scores[b], labels[b])}

    est = bootstrap_auc(scores, labels, cluster=bases, n_boot=500, seed=0)

    assert est.value == auc(scores, labels)
    assert {est.ci_low, est.ci_high} <= posibles


def test_bootstrap_auc_etiquetas_aleatorias_balanceadas_contiene_05():
    rng = np.random.default_rng(20261118)
    bases = np.repeat(np.arange(40), 12)
    labels = np.tile([True] * 6 + [False] * 6, 40)
    scores = rng.random(len(labels))

    est = bootstrap_auc(scores, labels, cluster=bases, seed=0)

    assert est.ci_low < 0.5 < est.ci_high
    assert abs(est.value - 0.5) < 0.05
