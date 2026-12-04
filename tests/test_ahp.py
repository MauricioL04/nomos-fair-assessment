import numpy as np
import pytest

from nomos.scoring.ahp import aggregate_judgments, ahp


def test_ejemplo_clasico_de_saaty():
    result = ahp([[1, 3, 5], [1 / 3, 1, 3], [1 / 5, 1 / 3, 1]])
    assert result.weights == pytest.approx((0.637, 0.258, 0.105), abs=1e-3)
    assert result.consistency_ratio == pytest.approx(0.033, abs=1e-3)
    assert result.consistent


def test_juicios_iguales_dan_pesos_iguales():
    result = ahp(np.ones((3, 3)))
    assert result.weights == pytest.approx((1 / 3, 1 / 3, 1 / 3))
    assert result.consistency_ratio == pytest.approx(0, abs=1e-9)


def test_juicios_circulares_son_inconsistentes():
    # S1 > S2 > S3 > S1: contradicción, debe fallar el umbral de 0.10.
    result = ahp([[1, 9, 1 / 9], [1 / 9, 1, 9], [9, 1 / 9, 1]])
    assert not result.consistent


def test_rechaza_matriz_no_reciproca():
    with pytest.raises(ValueError, match="recíproca"):
        ahp([[1, 3, 5], [3, 1, 3], [1 / 5, 1 / 3, 1]])


def test_agregacion_por_media_geometrica_conserva_reciprocidad():
    experto_a = [[1, 3, 5], [1 / 3, 1, 3], [1 / 5, 1 / 3, 1]]
    experto_b = [[1, 1 / 3, 1], [3, 1, 3], [1, 1 / 3, 1]]
    grupo = aggregate_judgments([experto_a, experto_b])
    assert grupo[0, 1] == pytest.approx(1.0)  # sqrt(3 * 1/3)
    assert grupo[0, 2] == pytest.approx(np.sqrt(5))
    assert np.allclose(grupo * grupo.T, 1.0)
    assert sum(ahp(grupo).weights) == pytest.approx(1.0)
