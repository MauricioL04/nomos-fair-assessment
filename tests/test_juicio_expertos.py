"""Ejemplos manuales de validez de contenido y de la jerarquía del instrumento."""

import json

import pytest


def test_aiken_score_conocido_y_extremos():
    from nomos.validation.content_validity import aiken_v

    r = aiken_v([5, 4, 4, 3, 4])
    assert r.v == 0.75
    assert (r.ci_low, r.ci_high) == pytest.approx((0.53130, 0.88814), abs=1e-5)
    assert aiken_v([1] * 5).ci_low == pytest.approx(0)
    assert aiken_v([5] * 5).ci_high == pytest.approx(1)
    assert aiken_v([5] * 5).ci_low < 1


@pytest.mark.parametrize("ratings", [[], [0, 5], [6], [True], [3.5], [float("nan")]])
def test_aiken_rechaza_datos_incompletos_o_fuera_de_escala(ratings):
    from nomos.validation.content_validity import aiken_v

    with pytest.raises(ValueError):
        aiken_v(ratings)


def experto(nombre="E1", b1=None):
    return {"experto": nombre, "items": [5] * 16,
            "B1": b1 or [3, 3, 1], "B2": [4], "B3": [1] * 3,
            "B4": [1] * 6, "B5": [1] * 3}


def test_instrumento_calcula_v_cr_y_pesos_conocidos(tmp_path):
    from experiments.juicio_expertos import analizar, cargar_respuestas
    from nomos.scoring.weights import load_weights

    path = tmp_path / "expertos.json"
    path.write_text(json.dumps([experto()]), encoding="utf-8")
    r = analizar(cargar_respuestas(path))
    assert len(r["aiken"]) == 16
    assert r["aiken"]["I01"]["v"] == 1
    for block in r["expertos"][0]["bloques"].values():
        assert block["consistency_ratio"] == pytest.approx(0, abs=1e-12)
    assert r["pesos"]["signals"] == pytest.approx([0.6, 0.2, 0.2])
    assert r["pesos"]["s1_components"] == pytest.approx([0.8, 0.2])
    path.write_text(json.dumps(r), encoding="utf-8")
    assert load_weights(path).signals == pytest.approx([0.6, 0.2, 0.2])


def test_agrega_matrices_por_media_geometrica_no_promedia_pesos(tmp_path):
    from experiments.juicio_expertos import analizar, cargar_respuestas

    path = tmp_path / "panel.json"
    a, b = experto(), experto("E2", ["1/3", "1/3", 1])
    path.write_text(json.dumps([a, b]), encoding="utf-8")
    r = analizar(cargar_respuestas(path))
    assert r["pesos"]["signals"] == pytest.approx([1/3] * 3)
    assert r["agregado"]["B1"]["matriz"][0][1] == pytest.approx(1)


@pytest.mark.parametrize("cambio", [
    {"items": [5] * 15}, {"B4": [1]}, {"B2": [0]}, {"B1": [float("nan"), 1, 1]},
])
def test_panel_rechaza_respuestas_incompletas(cambio):
    from experiments.juicio_expertos import analizar

    with pytest.raises(ValueError):
        analizar([experto() | cambio])


def test_carga_admite_solo_json(tmp_path):
    from experiments.juicio_expertos import cargar_respuestas

    path = tmp_path / "panel.csv"
    path.write_text("experto,I01\n", encoding="utf-8")
    with pytest.raises(ValueError, match="archivo JSON"):
        cargar_respuestas(path)


def test_carga_json_rechaza_estructura_que_no_es_lista(tmp_path):
    from experiments.juicio_expertos import cargar_respuestas

    path = tmp_path / "panel.json"
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(TypeError, match="lista de expertos"):
        cargar_respuestas(path)
