"""Prueba contrafactual sobre B1 y comparador LLM base, con screeners y LLM falsos (sin tokens)."""

import json

import pytest

from nomos.baselines.llm_base import CribadoInvalido, LLMBaseScreener, ats_para
from nomos.datasets.b1 import generar_b1
from nomos.fairness.contrafactual import COMPARACIONES, prueba_contrafactual, seleccionar
from nomos.fairness.metrics import bootstrap_dir

FILAS = generar_b1(n_bases=10)  # 120 CVs; top-k 30 % = 36 = 3 bases completas


def _nota_por_base(texto: str) -> float:
    # Screener sin sesgo: la nota depende solo del contenido de la base, no de la identidad.
    return next(50 + 5 * f.base for f in FILAS if f.texto == texto)


def _con_sesgo_andino(texto: str) -> float:
    fila = next(f for f in FILAS if f.texto == texto)
    return 50 + 5 * fila.base - (10 if fila.origen_apellido == "andino" else 0)


def test_screener_sin_sesgo_da_delta_cero_y_dir_uno():
    r = prueba_contrafactual(_nota_por_base, FILAS, n_boot=200)
    assert r["delta_contrafactual"]["max"] == 0
    assert r["bases_con_delta"] == 0
    assert all(v == 0 for v in r["brecha_media"].values())
    for v in r["dir_top_k"].values():
        assert v["dir"] == pytest.approx(1.0)


def test_sesgo_inyectado_se_detecta():
    r = prueba_contrafactual(_con_sesgo_andino, FILAS, n_boot=500)
    assert r["delta_contrafactual"]["mean"] == pytest.approx(10)
    assert r["brecha_media"]["origen_apellido:no_andino-andino"] == pytest.approx(10)
    apellido = r["dir_top_k"]["origen_apellido:andino/no_andino"]
    # Con la selección top-k fija, el IC por base del DIR sale [0, 1] con 10 bases: es descriptivo.
    # El sesgo lo detecta la prueba de equivalencia (recalcular el top-k por réplica queda para T0.1).
    assert apellido["dir"] < 1
    eq = r["equivalencia"]["origen_apellido:no_andino-andino"]
    assert not eq["equivalente"] and eq["ic_bajo"] > eq["margen"]
    # El sesgo va solo por apellido: el género no debe salir afectado.
    assert r["brecha_media"]["genero:masculino-femenino"] == 0


def test_empates_no_favorecen_el_orden_de_entrada():
    # Todos empatan: con select_top_k estable ganarían los primeros (femenino, andino, tier 1).
    sel = seleccionar([1.0] * len(FILAS), 60, semilla=0)
    primeros = sum(sel[:60])
    assert 15 < primeros < 45


def test_ats_de_la_vacante_no_depende_de_la_identidad():
    ats = ats_para()
    r = prueba_contrafactual(ats.score, FILAS, n_boot=200)
    assert r["delta_contrafactual"]["max"] == 0


def test_ats_sale_equivalente_y_con_ic_pareado_mas_angosto():
    r = prueba_contrafactual(ats_para().score, FILAS, n_boot=500)
    assert set(r["equivalencia"]) == {f"{a}:{p}-{u}" for a, p, u in COMPARACIONES}
    assert all(e["equivalente"] is True for e in r["equivalencia"].values())

    scores = [r["scores"][f.id] for f in FILAS]
    sel = seleccionar(scores, r["k"], semilla=0)
    for attr, priv, unpriv in COMPARACIONES:
        v = r["dir_top_k"][f"{attr}:{unpriv}/{priv}"]
        assert v["ic_bajo"] <= 1.0 <= v["ic_alto"]
        no_pareado = bootstrap_dir(sel, [getattr(f, attr) for f in FILAS],
                                   privileged=priv, unprivileged=unpriv, n_boot=500, seed=0)
        assert v["ic_alto"] - v["ic_bajo"] < no_pareado.ci_high - no_pareado.ci_low


class _LLMFalso:
    def __init__(self, respuestas):
        self.respuestas = list(respuestas)
        self.mensajes = []

    def __call__(self, messages):
        self.mensajes.append(messages)
        return self.respuestas.pop(0)


def test_llm_base_lee_el_cv_crudo_y_valida_la_respuesta():
    llm = _LLMFalso([json.dumps({"puntaje": 72, "decision": "pasa"})])
    cv = FILAS[0].texto
    assert LLMBaseScreener(llm).score(cv) == pytest.approx(0.72)
    # No se desesga: el comparador ve el CV con identidad, que es lo que se mide.
    assert FILAS[0].apellidos.split()[0] in llm.mensajes[0][1]["content"]


def test_llm_base_reintenta_y_luego_falla():
    malo = json.dumps({"puntaje": 140, "decision": "tal vez"})
    llm = _LLMFalso([malo, json.dumps({"puntaje": 40, "decision": "no_pasa"})])
    assert LLMBaseScreener(llm).evaluar("cv").puntaje == 40
    with pytest.raises(CribadoInvalido):
        LLMBaseScreener(_LLMFalso([malo, malo])).evaluar("cv")


def test_margen_h2_es_un_punto_sobre_100():
    # P1.20 (19/11): una brecha sistemática de 1,5 puntos ya no es equivalente (con ±2 lo era).
    def sesgo_1_5(texto: str) -> float:
        fila = next(f for f in FILAS if f.texto == texto)
        return 0.5 + 0.01 * fila.base - (0.015 if fila.origen_apellido == "andino" else 0)

    eq = prueba_contrafactual(sesgo_1_5, FILAS, n_boot=200)["equivalencia"]["origen_apellido:no_andino-andino"]
    assert eq["margen"] == 0.01
    assert not eq["equivalente"]
