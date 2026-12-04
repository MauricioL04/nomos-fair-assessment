import numpy as np
import pytest

from nomos.fairness.metrics import (
    bootstrap_dir,
    counterfactual_deltas,
    disparate_impact_ratio,
    equivalencia,
    select_top_k,
    summarize_deltas,
)


def _grupos(sel_priv, n_priv, sel_unpriv, n_unpriv):
    selected = [True] * sel_priv + [False] * (n_priv - sel_priv)
    selected += [True] * sel_unpriv + [False] * (n_unpriv - sel_unpriv)
    group = ["h"] * n_priv + ["m"] * n_unpriv
    return selected, group


def test_dir_calculo_basico():
    selected, group = _grupos(10, 20, 4, 20)  # 0.5 vs 0.2
    assert disparate_impact_ratio(selected, group, privileged="h", unprivileged="m") == pytest.approx(0.4)


def test_dir_sin_disparidad_es_uno():
    selected, group = _grupos(5, 10, 5, 10)
    assert disparate_impact_ratio(selected, group, privileged="h", unprivileged="m") == pytest.approx(1.0)


def test_bootstrap_contiene_el_valor_y_se_estrecha_con_mas_datos():
    chico = bootstrap_dir(*_grupos(5, 10, 3, 10), privileged="h", unprivileged="m")
    grande = bootstrap_dir(*_grupos(500, 1000, 300, 1000), privileged="h", unprivileged="m")
    for est in (chico, grande):
        assert est.ci_low <= est.value <= est.ci_high
    assert (grande.ci_high - grande.ci_low) < (chico.ci_high - chico.ci_low)


def test_top_k():
    assert list(select_top_k([0.2, 0.9, 0.5, 0.7], 2)) == [False, True, False, True]


def test_gemelos_sin_sesgo_dan_delta_cero():
    scores = {
        "cv-01": {"maria_quispe": 0.71, "juan_perez": 0.71},
        "cv-02": {"maria_quispe": 0.40, "juan_perez": 0.40},
    }
    assert summarize_deltas(counterfactual_deltas(scores))["max"] == 0


def test_gemelos_con_sesgo_se_detectan():
    scores = {"cv-01": {"maria_quispe": 0.55, "juan_perez": 0.71}}
    assert counterfactual_deltas(scores)["cv-01"] == pytest.approx(0.16)


def test_control_positivo_detecta_sesgo_inyectado():
    # Mismo principio que FairCVdb: se inyecta un sesgo conocido y el monitor debe verlo.
    rng = np.random.default_rng(1)
    group = np.array(["h"] * 300 + ["m"] * 300)
    merit = rng.normal(size=600)
    biased = merit + np.where(group == "h", 0.8, 0.0)
    est = bootstrap_dir(select_top_k(biased, 150), group, privileged="h", unprivileged="m")
    assert est.ci_high < 0.8


def _gemelos():
    # 40 bases × (h, m); dentro de cada base ambos tienen la misma selección.
    bases = [str(b) for b in range(40) for _ in (0, 1)]
    grupos = ["h", "m"] * 40
    seleccion = [b % 3 == 0 for b in range(40) for _ in (0, 1)]
    return seleccion, grupos, bases


def test_bootstrap_por_base_con_gemelos_identicos_da_ic_degenerado():
    seleccion, grupos, bases = _gemelos()
    est = bootstrap_dir(seleccion, grupos, privileged="h", unprivileged="m", cluster=bases)
    assert (est.value, est.ci_low, est.ci_high) == (1.0, 1.0, 1.0)


def test_sin_cluster_se_mantiene_el_comportamiento_anterior():
    # Mismo caso: el bootstrap no pareado da un IC ancho.
    seleccion, grupos, _ = _gemelos()
    est = bootstrap_dir(seleccion, grupos, privileged="h", unprivileged="m")
    assert est.ci_high - est.ci_low > 0.1


def test_bootstrap_por_base_sigue_viendo_el_sesgo():
    # Con gemelos separados de forma sistemática el IC pareado no debe tapar la brecha.
    bases = [str(b) for b in range(40) for _ in (0, 1)]
    grupos = ["h", "m"] * 40
    seleccion = [b % (2 if g == "h" else 4) == 0 for b in range(40) for g in ("h", "m")]  # 0.5 vs 0.25
    est = bootstrap_dir(seleccion, grupos, privileged="h", unprivileged="m", cluster=bases)
    assert est.value == pytest.approx(0.5)
    assert est.ci_low <= est.value <= est.ci_high < 1


def test_equivalencia_con_brechas_nulas():
    r = equivalencia([0.0] * 40, margen=0.01)
    assert r.equivalente and r.ic_bajo == r.ic_alto == 0.0


def test_no_hay_equivalencia_con_brecha_sistematica():
    assert not equivalencia([0.05] * 40, margen=0.01).equivalente


@pytest.mark.parametrize("diferencias", [[], [0.0]])
def test_equivalencia_exige_al_menos_dos_bases(diferencias):
    with pytest.raises(ValueError, match="2 bases"):
        equivalencia(diferencias, margen=0.01)


def test_equivalencia_usa_ic_al_90():
    # Con alpha=0.05 el IC es el de 1 − 2·alpha (TOST): más angosto que el del 95 %.
    rng = np.random.default_rng(3)
    d = rng.normal(0, 0.03, size=60)
    tost = equivalencia(d, margen=0.01)
    ancho = equivalencia(d, margen=0.01, alpha=0.025)
    assert tost.ic_alto - tost.ic_bajo < ancho.ic_alto - ancho.ic_bajo
    assert tost.media == pytest.approx(float(np.mean(d)))
