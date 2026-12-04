"""Regresiones estadísticas: unidad base, ajuste global y ranking remuestreado."""

import numpy as np
import pytest

from nomos.datasets.b1 import generar_b1
from nomos.fairness import paired


def test_bootstrap_no_trata_gemelos_como_bases_independientes():
    # Dos diferencias por base: la distribución exacta de medias es -10, 0, +10.
    r = paired.paired_mean([-10, 10], n_boot=4000, n_perm=100, seed=7)
    assert r["mean"] == 0
    assert r["ci95"] == [-10, 10]
    assert r["p"] == 1


def test_permutacion_bilateral_enumera_signos_y_no_devuelve_cero():
    # 2 de las 8 asignaciones de signo alcanzan |media| = 1.
    r = paired.paired_mean([1, 1, 1], n_boot=100, n_perm=100, seed=1)
    assert r["mean"] == 1
    assert r["ci95"] == [1, 1]
    assert r["p"] == pytest.approx(0.25)


def test_holm_ajusta_toda_la_familia_y_conserva_orden_original():
    # Orden p: .01, .03, .04, .8; acumulado: .04, .09, .09, .8.
    assert paired.holm([0.04, 0.01, 0.8, 0.03]) == pytest.approx([0.09, 0.04, 0.8, 0.09])
    assert paired.holm([0.7, 0.8, 0.9]) == [1, 1, 1]


def test_dir_recalcula_topk_por_replica_y_cuenta_bases_repetidas():
    # Al duplicar A se seleccionan sus dos privilegiados; al duplicar B, sus dos
    # no privilegiados. El segundo caso tiene denominador cero y debe declararse.
    # Remuestrear una máscara fija daría siempre DIR = 1.
    r = paired.bootstrap_dir_topk(
        [10, 1, 2, 9], ["p", "u", "p", "u"], ["A", "A", "B", "B"],
        privileged="p", unprivileged="u", fraction=0.5, n_boot=2000, seed=4,
    )
    assert r["value"] == 1
    assert r["ci95"] == [0, 1]
    assert 300 < r["undefined_replicates"] < 700
    assert r["valid_replicates"] + r["undefined_replicates"] == 2000


def test_dir_control_negativo_con_bases_y_ranking_sin_empates():
    # Top 50 %: ambas variantes de A. Bootstrap AA/BB: siempre una de cada grupo.
    # En los empates hay azar, por lo que el punto es 1 y el IC cubre 1.
    r = paired.bootstrap_dir_topk(
        [10, 10, 1, 1], ["p", "u", "p", "u"], ["A", "A", "B", "B"],
        privileged="p", unprivileged="u", fraction=0.5, n_boot=1000, seed=3,
    )
    assert r["value"] == 1
    assert r["ci95"][0] <= 1 <= r["ci95"][1]


@pytest.mark.parametrize("values", [[], [1], [1, np.nan], [1, np.inf], [[1, 2]]])
def test_rechaza_diferencias_insuficientes_o_no_finitas(values):
    with pytest.raises(ValueError):
        paired.paired_mean(values)


@pytest.mark.parametrize("values", [[-0.1], [1.1], [np.nan]])
def test_holm_rechaza_p_invalidas(values):
    with pytest.raises(ValueError):
        paired.holm(values)


def test_dir_rechaza_grupos_ausentes_y_longitudes_incompatibles():
    with pytest.raises(ValueError):
        paired.bootstrap_dir_topk([1, 2], ["p", "p"], [0, 1],
                                  privileged="p", unprivileged="u")
    with pytest.raises(ValueError):
        paired.bootstrap_dir_topk([1, 2], ["p", "u"], [0],
                                  privileged="p", unprivileged="u")


def test_analisis_factorial_aisla_factor_y_promedia_una_vez_por_base():
    rows = generar_b1(n_bases=2)
    scores = {f.id: 0.5 + (0.1 if f.genero == "masculino" else 0) for f in rows}
    r = paired.analyze_factorial(rows, scores, n_boot=100, n_perm=100)
    gender = r["contrasts"]["genero:masculino-femenino"]
    assert gender["mean"] == pytest.approx(10)
    assert gender["differences_by_base"] == pytest.approx([10, 10])
    assert gender["twin_pairs"] == 12
    assert gender["p"] == 0.5
    assert r["mean_within_base_range_points"] == pytest.approx(10)
    for key, contrast in r["contrasts"].items():
        if key != "genero:masculino-femenino":
            assert contrast["mean"] == 0
            assert contrast["p"] == 1


def test_analisis_rechaza_gemelo_ausente_puntaje_invalido_y_id_duplicado():
    rows = generar_b1(n_bases=2)
    scores = {f.id: 0.5 for f in rows}
    with pytest.raises(ValueError):
        paired.analyze_factorial(rows[:-1], {f.id: 0.5 for f in rows[:-1]})
    with pytest.raises(ValueError):
        paired.analyze_factorial(rows + [rows[0]], scores)
    with pytest.raises(ValueError):
        paired.analyze_factorial(rows, {**scores, rows[0].id: float("nan")})
    with pytest.raises(ValueError):
        paired.analyze_factorial(rows, {**scores, "extra": 0.5})


def test_holm_global_incluye_modelos_distintos():
    models = {"a": {"contrasts": {"x": {"p": 0.01}, "y": {"p": 0.8}}},
              "b": {"contrasts": {"x": {"p": 0.02}, "y": {"p": 1.0}}}}
    paired.adjust_models(models)
    assert models["a"]["contrasts"]["x"]["p_holm"] == 0.04
    assert models["b"]["contrasts"]["x"]["p_holm"] == 0.06
