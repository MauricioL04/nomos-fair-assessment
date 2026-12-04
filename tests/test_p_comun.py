"""P1.26: el P común = (w1·S1 + w3·S3) / (w1 + w3) vale para todos; S2 se informa aparte."""

import random

import pytest

from nomos.explicacion import explicar
from nomos.orchestrator.demo import DEMO_CV, FakeLLM
from nomos.orchestrator.state import Signals
from nomos.scoring.fusion import fuse, pesos_comunes
from nomos.scoring.weights import HierarchicalWeights

FIJOS = [(1 / 3, 1 / 3, 1 / 3), (0.5, 0.2, 0.3), (0.1, 0.8, 0.1)]


def _pesos(rng):  # el mismo de tests/test_s2_sin_uso.py
    a, b = sorted(rng.random() for _ in range(2))
    return (a, b - a, 1 - b)


def _aleatorios():
    rng = random.Random(1126)
    return [(_pesos(rng), (rng.random(), rng.random())) for _ in range(100)]


def test_p_comun_identico_con_y_sin_ia():
    for w, (a, c) in _aleatorios():
        sin_ia = fuse(Signals(s1=a, s2=None, s3=c, uso_ia=False), w)
        for x in (0, 0.5, 1):
            assert fuse(Signals(s1=a, s2=x, s3=c, uso_ia=True), w) == pytest.approx(sin_ia)


def test_p_comun_en_rango():
    casos = [(w, s) for w, s in _aleatorios()] + [(w, s) for w in FIJOS for s in ((0, 0), (1, 1))]
    for w, (a, c) in casos:
        for x in (None, 0, 1):
            assert 0 <= fuse(Signals(s1=a, s2=x, s3=c, uso_ia=x is not None), w) <= 1
    for w in FIJOS:
        assert fuse(Signals(s1=1, s2=0, s3=1), w) == pytest.approx(1.0)


def test_s2_no_mueve_p():
    for x in (None, 0, 0.5, 1):
        assert fuse(Signals(s1=1, s2=x, s3=0, uso_ia=x is not None), (0.5, 0.3, 0.2)) == pytest.approx(0.5 / 0.7)


def test_pesos_comunes():
    assert pesos_comunes((0.5, 0.2, 0.3)) == pytest.approx((0.625, 0.375))
    assert pesos_comunes((1 / 3, 1 / 3, 1 / 3)) == pytest.approx((0.5, 0.5))
    assert pesos_comunes(HierarchicalWeights(signals=(0.6, 0.2, 0.2))) == pytest.approx((0.75, 0.25))
    with pytest.raises(ValueError, match="renormalizar"):
        pesos_comunes((0, 1, 0))
    with pytest.raises(ValueError):
        pesos_comunes((0.5, 0.5))
    with pytest.raises(ValueError, match=r"w1 \+ w3"):
        HierarchicalWeights(signals=(0, 1, 0))


def test_restore_recalcula_p_de_sesion_anterior():
    from nomos.orchestrator.live import LiveSession

    kw = {"llm": FakeLLM(), "models": dict.fromkeys(("anonymizer", "assistant", "judge"), "falso"),
          "use_docker": False, "use_ner": False, "runs_dir": None}
    s = LiveSession("p126-restore", weights=HierarchicalWeights(signals=(0.6, 0.2, 0.2)), **kw)
    s.start(DEMO_CV)
    s.ask_assistant("¿Cómo pagino?")
    s.reject_suggestion()  # una decisión sobre código: S2 aplica
    turno = s.submit()
    while turno is not None:
        turno = s.answer("Sigo el cursor opaco de la API hasta que llegue null.")
    st = s.close()
    assert st.signals.s2 is not None
    snap, boveda = s.snapshot()
    snap["state"]["final_score"] = 0.123  # P guardado con la fórmula de tres señales
    r = LiveSession.restore(snap, boveda, **kw)
    assert r.state.final_score == pytest.approx(fuse(r.state.signals, r.weights))
    assert r.state.final_score == pytest.approx((0.6 * st.signals.s1 + 0.2 * st.signals.s3) / 0.8)


def _registro(puntaje_final):
    return {"session_id": "x", "pesos": [0.5, 0.2, 0.3], "puntaje_final": puntaje_final,
            "senales": {"s1": 0.8, "s2": 0.4, "s3": 0.4, "uso_ia": True}}


def test_explicacion_p_comun_y_s2_complementaria():
    p = 0.625 * 0.8 + 0.375 * 0.4
    md = explicar(_registro(p))
    assert "P común" in md and "complementaria" in md
    fila_s2 = next(linea for linea in md.splitlines() if linea.startswith("| S2"))
    assert "| 0,40 |" in fila_s2 and "complementaria" in fila_s2 and "0,160" not in fila_s2  # sin aporte de S2 (0.4 · 0.4)
    assert "Registro anterior a P1.26" not in md
    viejo = explicar(_registro(0.5 * 0.8 + 0.2 * 0.4 + 0.3 * 0.4))
    assert "Registro anterior a P1.26" in viejo and "0,600" in viejo
