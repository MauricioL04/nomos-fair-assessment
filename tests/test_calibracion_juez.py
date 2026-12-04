"""Regresiones de acuerdo ordinal y del ejecutor B3, sin llamadas externas."""

import json

import pytest

from experiments import b3_calibracion_juez as b3
from nomos.validation import agreement


def test_qwk_perfecto_invertido_y_desacuerdo_conocido():
    assert agreement.quadratic_weighted_kappa([0, 1, 2, 3], [0, 1, 2, 3]) == 1
    assert agreement.quadratic_weighted_kappa([0, 1, 2, 3], [3, 2, 1, 0]) == -1
    # Error cuadrático observado=1/4; esperado=2 => kappa=7/8.
    assert agreement.quadratic_weighted_kappa([0, 1, 2, 3], [0, 1, 2, 2]) == pytest.approx(7/8)
    assert agreement.quadratic_weighted_kappa([2, 2], [2, 2]) is None


@pytest.mark.parametrize("a,b", [([], []), ([0], [0, 1]), ([4], [1]),
                                    ([0.5], [1]), ([True], [1])])
def test_qwk_rechaza_niveles_invalidos(a, b):
    with pytest.raises(ValueError):
        agreement.quadratic_weighted_kappa(a, b)


def test_icc_absoluto_penaliza_desplazamiento_sistematico():
    assert agreement.icc_2_1([0, 1, 2], [0, 1, 2]) == 1
    # MSR=2, MSC=1.5, MSE=0: ICC(2,1)=2/(2+2*1.5/3)=2/3.
    assert agreement.icc_2_1([0, 1, 2], [1, 2, 3]) == pytest.approx(2/3)
    assert agreement.icc_2_1([1, 1], [1, 1]) is None


def test_resumen_calibracion_matriz_y_bootstrap_reproducible():
    filas = [{"pregunta_id": f"Q-{i}", "nivel_previsto": a, "nivel_juez": b,
              "nivel_juez_continuo": float(b)}
             for i, (a, b) in enumerate(zip([0, 1, 2, 3], [0, 1, 2, 2], strict=True))]
    r = b3.resumen(filas, n_boot=200)
    assert r["qwk"] == pytest.approx(7/8)
    assert r["exactitud"] == 0.75
    assert r["exactitud_mas_menos_1"] == 1
    assert r["matriz_confusion"] == [[1, 0, 0, 0], [0, 1, 0, 0],
                                      [0, 0, 1, 0], [0, 0, 1, 0]]
    assert r["qwk_ic95"] == b3.resumen(filas, n_boot=200)["qwk_ic95"]
    assert r["bootstrap_validas"] + r["bootstrap_indefinidas"] == 200


def test_b3_exige_confirmacion_antes_de_crear_cliente(tmp_path, monkeypatch):
    def prohibido():
        pytest.fail("Se creó el cliente sin confirmar costo")

    monkeypatch.setattr(b3, "LLMClient", prohibido)
    dataset = tmp_path / "b3.jsonl"
    dataset.write_text(json.dumps({"id": "r1", "pregunta_id": "Q-001",
                                   "nivel": 0, "texto": "No sé"}), encoding="utf-8")
    with pytest.raises(ValueError, match="confirmo-costo"):
        b3.correr("juez", dataset, tmp_path / "out.json")


def test_b3_reanuda_sin_repetir_y_guarda_antes_de_un_fallo(tmp_path, monkeypatch):
    dataset, out = tmp_path / "b3.jsonl", tmp_path / "out.json"
    dataset.write_text("\n".join(json.dumps({"id": f"r{i}", "pregunta_id": "Q-001",
                                            "nivel": i, "texto": f"respuesta {i}"})
                                   for i in range(2)), encoding="utf-8")
    monkeypatch.setattr(b3, "LLMClient", lambda: object())

    def puntuar(transcript, **kwargs):
        if kwargs["session_id"] == "B3:r1":
            raise RuntimeError("interrupción simulada")
        return {"s3": 0, "preguntas": [{"criterios": {"c": {"nivel": 0}},
                                         "llamada": {}, "respuesta": "respuesta 0"}]}

    monkeypatch.setattr(b3, "score_s3_detalle", puntuar)
    with pytest.raises(RuntimeError, match="simulada"):
        b3.correr("juez", dataset, out, confirmo_costo=True, n_boot=20)
    assert [f["id"] for f in json.loads(out.read_text())["filas"]] == ["r0"]

    def continuar(transcript, **kwargs):
        assert kwargs["session_id"] == "B3:r1"
        return {"s3": 0.5, "preguntas": [{"criterios": {"a": {"nivel": 1},
                                                           "b": {"nivel": 2}},
                                           "llamada": {}, "respuesta": "respuesta 1"}]}

    monkeypatch.setattr(b3, "score_s3_detalle", continuar)
    r = b3.correr("juez", dataset, out, confirmo_costo=True, n_boot=20)
    assert len(r["filas"]) == 2
    assert r["filas"][1]["nivel_juez"] == 2  # media 1.5, empate hacia arriba
    assert r["filas"][1]["nivel_juez_continuo"] == 1.5
    assert r["estado"] == "completo"

    def cliente_prohibido():
        pytest.fail("No debe crear cliente al recalcular un reporte completo")

    monkeypatch.setattr(b3, "LLMClient", cliente_prohibido)
    assert b3.correr("juez", dataset, out, n_boot=20)["resumen"] == r["resumen"]
    with pytest.raises(ValueError, match="otro modelo o dataset"):
        b3.correr("otro", dataset, out, confirmo_costo=True)


def test_bootstrap_qwk_remuestrea_preguntas_completas_y_conserva_sensibilidad():
    # Una pregunta con acuerdo perfecto y otra completamente invertida.
    # Las remuestras de preguntas AA/AB/BB producen QWK 1/0/-1.
    filas = [{"pregunta_id": pregunta, "nivel_previsto": nivel,
              "nivel_juez": nivel if pregunta == "A" else 3 - nivel,
              "nivel_juez_continuo": float(nivel if pregunta == "A" else 3 - nivel)}
             for pregunta in ("A", "B") for nivel in [0, 1, 2, 3] * 3]
    r = b3.resumen(filas, n_boot=1000)
    assert r["n_preguntas"] == 2
    assert r["qwk"] == 0
    assert r["qwk_ic95"] == [-1, 1]
    assert -0.8 < r["qwk_ic95_por_respuesta"][0] < 0
    assert 0 < r["qwk_ic95_por_respuesta"][1] < 0.8
    assert "pregunta_id" in r["ic_metodo"]
    assert r == b3.resumen(filas, n_boot=1000)


def test_resumen_sin_calificaciones_validas_conserva_contador_de_fallos():
    r = b3.resumen([], fallos=[{"id": "r0", "error": "JSON inválido"}], n_boot=20)
    assert r["n"] == 0
    assert r["n_preguntas"] == 0
    assert r["fallos_juez"] == 1
    assert r["qwk"] is None
    assert r["qwk_ic95"] == [None, None]
    assert r["qwk_ic95_por_respuesta"] == [None, None]


@pytest.mark.parametrize("modo", ["json_invalido", "nivel_fuera_de_rango"])
def test_b3_registra_valueerror_continua_y_reintenta_fallos_sin_contarlos(tmp_path, monkeypatch, modo):
    dataset, out = tmp_path / "b3.jsonl", tmp_path / "out.json"
    dataset.write_text("\n".join(json.dumps({"id": f"r{i}", "pregunta_id": "Q-001",
                                            "nivel": i, "texto": f"respuesta {i}"})
                                   for i in range(2)), encoding="utf-8")
    monkeypatch.setattr(b3, "LLMClient", lambda: object())

    def puntuar(transcript, **kwargs):
        if kwargs["session_id"] == "B3:r0":
            if modo == "json_invalido":
                raise ValueError("El juez no devolvió JSON")
            nivel = 4
        else:
            # El fallo anterior debe estar guardado antes de esta llamada.
            assert json.loads(out.read_text(encoding="utf-8"))["fallos"][0]["id"] == "r0"
            nivel = 1
        return {"s3": nivel / 3, "preguntas": [{"criterios": {"c": {"nivel": nivel}},
                                                "llamada": {}, "respuesta": "respuesta"}]}

    monkeypatch.setattr(b3, "score_s3_detalle", puntuar)
    r = b3.correr("juez", dataset, out, confirmo_costo=True, n_boot=20)
    assert r["estado"] == "parcial"
    assert [f["id"] for f in r["filas"]] == ["r1"]
    assert r["resumen"]["n"] == 1
    assert r["resumen"]["fallos_juez"] == 1
    assert len(r["fallos"]) == 1
    assert set(r["fallos"][0]) == {"id", "error"}
    # El mismo error cacheado no duplica el contador al reanudar.
    assert b3.correr("juez", dataset, out, confirmo_costo=True, n_boot=20)["resumen"]["fallos_juez"] == 1

    def corregido(transcript, **kwargs):
        assert kwargs["session_id"] == "B3:r0"
        return {"s3": 0, "preguntas": [{"criterios": {"c": {"nivel": 0}},
                                         "llamada": {}, "respuesta": "respuesta"}]}

    monkeypatch.setattr(b3, "score_s3_detalle", corregido)
    r = b3.correr("juez", dataset, out, confirmo_costo=True, n_boot=20)
    assert r["estado"] == "completo"
    assert r["fallos"] == []
    assert r["resumen"]["n"] == 2
    assert r["resumen"]["fallos_juez"] == 0
