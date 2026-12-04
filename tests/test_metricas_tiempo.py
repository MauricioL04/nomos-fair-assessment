"""Métricas descriptivas de tiempo en `interaction_metrics` y prueba de que no tocan el puntaje.

LLM falso, reloj falso, sin Docker ni NER.
"""

import json
from datetime import UTC, datetime, timedelta

from nomos.config import EXERCISES_DIR
from nomos.orchestrator.demo import DEMO_ANSWERS, DEMO_CV, FakeLLM, demo_events
from nomos.orchestrator.live import LiveSession
from nomos.orchestrator.session import run_session
from nomos.orchestrator.state import InteractionEvent
from nomos.scoring.interaction_metrics import interaction_metrics

T0 = datetime(2026, 10, 1, 9, 0, tzinfo=UTC)
MODELOS = {"anonymizer": "falso", "assistant": "falso", "judge": "falso"}
CAMPOS_TIEMPO = ("tiempo_limite_s", "tiempo_usado_s", "fraccion_tiempo_usado", "entrega_automatica")


def _e(kind, minutos=0, **payload):
    return InteractionEvent(ts=T0 + timedelta(minutes=minutos), kind=kind, payload=payload)


class Reloj:
    def __init__(self) -> None:
        self.ahora = T0

    def __call__(self) -> datetime:
        return self.ahora

    def avanzar(self, **kw) -> None:
        self.ahora += timedelta(**kw)


# --- Unidad -----------------------------------------------------------------------------------


def test_sin_time_start_las_metricas_de_tiempo_quedan_vacias():
    m = interaction_metrics([_e("prompt", text="hola")], submitted_at=T0 + timedelta(minutes=5))
    assert (m.tiempo_limite_s, m.tiempo_usado_s, m.fraccion_tiempo_usado) == (None, None, None)
    assert m.entrega_automatica is False


def test_ejercicio_abierto_no_tiene_tiempo_usado():
    m = interaction_metrics([_e("time_start", limit_s=5400), _e("edit", 10, inserted=5)])
    assert m.tiempo_limite_s == 5400 and m.tiempo_usado_s is None and m.fraccion_tiempo_usado is None


def test_entrega_manual_mide_desde_time_start_hasta_submitted_at():
    events = [_e("time_start", limit_s=5400), _e("edit", 10, inserted=5)]
    m = interaction_metrics(events, submitted_at=T0 + timedelta(minutes=45))
    assert m.tiempo_usado_s == 2700.0 and m.fraccion_tiempo_usado == 0.5
    assert m.entrega_automatica is False


def test_vencimiento_usa_el_deadline_y_no_el_momento_en_que_se_detecto():
    deadline = T0 + timedelta(minutes=90)
    events = [
        _e("time_start", limit_s=5400),
        # Se detecta 30 minutos tarde (la siguiente petición llegó recién entonces).
        _e("time_expired", 120, deadline=deadline.isoformat()),
    ]
    m = interaction_metrics(events)
    assert m.tiempo_usado_s == 5400.0 and m.fraccion_tiempo_usado == 1.0
    assert m.entrega_automatica is True


def test_sin_limite_hay_tiempo_usado_pero_no_fraccion():
    m = interaction_metrics([_e("time_start", limit_s=None)], submitted_at=T0 + timedelta(seconds=90))
    assert m.tiempo_limite_s is None and m.tiempo_usado_s == 90.0 and m.fraccion_tiempo_usado is None


def test_las_metricas_de_tiempo_van_en_el_dict_y_no_cambian_las_demas():
    events = [_e("prompt", text="¿cómo pagino?"), _e("suggestion", text="..."), _e("accept", chars=10)]
    antes = interaction_metrics(events).to_dict()
    con_tiempo = interaction_metrics(
        [_e("time_start", limit_s=600), *events], submitted_at=T0 + timedelta(minutes=5)
    ).to_dict()
    assert set(CAMPOS_TIEMPO) <= set(con_tiempo)
    assert {k: v for k, v in con_tiempo.items() if k not in CAMPOS_TIEMPO} == {
        k: v for k, v in antes.items() if k not in CAMPOS_TIEMPO
    }


# --- Sesión en vivo ----------------------------------------------------------------------------


def _sesion(reloj, llm=None, time_limit=timedelta(minutes=90)) -> LiveSession:
    s = LiveSession(
        "s-tiempo", llm=llm or FakeLLM(), models=MODELOS, use_docker=False, use_ner=False,
        runs_dir=None, time_limit=time_limit, clock=reloj,
    )
    s.start(DEMO_CV)
    return s


def _entrevistar(s: LiveSession, primera: str | None) -> None:
    pregunta = primera
    while pregunta is not None:
        pregunta = s.answer("Sigo el cursor y comparo instantes.")


def test_la_entrega_manual_no_agrega_eventos_al_log_pero_se_mide():
    reloj = Reloj()
    s = _sesion(reloj)
    reloj.avanzar(minutes=20)
    s.save_code("x = 1\n")
    antes = [e.kind for e in s.state.artifact.events]
    s.submit()
    assert [e.kind for e in s.state.artifact.events] == antes  # el log del juez de S2 no cambia
    m = s.metrics()
    assert m["tiempo_usado_s"] == 1200.0 and m["entrega_automatica"] is False
    # Sobrevive a guardar y retomar la sesión.
    sesion, boveda = s.snapshot()
    json.dumps(sesion)
    r = LiveSession.restore(
        sesion, boveda, llm=FakeLLM(), models=MODELOS, use_docker=False, use_ner=False,
        runs_dir=None, clock=reloj,
    )
    assert r.metrics()["tiempo_usado_s"] == 1200.0


def test_restore_acepta_sesiones_guardadas_sin_submitted_at():
    reloj = Reloj()
    sesion, boveda = _sesion(reloj).snapshot()
    del sesion["submitted_at"]
    r = LiveSession.restore(
        sesion, boveda, llm=FakeLLM(), models=MODELOS, use_docker=False, use_ner=False,
        runs_dir=None, clock=reloj,
    )
    assert r.submitted_at is None and r.metrics()["tiempo_usado_s"] is None


def test_el_vencimiento_marca_entrega_automatica():
    reloj = Reloj()
    s = _sesion(reloj)
    reloj.avanzar(minutes=100)
    assert s.check_deadline()
    m = s.metrics()
    assert m["entrega_automatica"] is True and m["tiempo_usado_s"] == 5400.0


# --- El puntaje no cambia ----------------------------------------------------------------------


def _cerrar(s: LiveSession) -> tuple:
    _entrevistar(s, s.state.transcript[-1].text if s.state.transcript else None)
    state = s.close()
    juez = [c["messages"] for c in s.llm.calls if c["role"] == "judge"]
    return state.signals.model_dump(), state.final_score, juez


def test_el_tiempo_de_entrega_no_cambia_s1_s2_s3_ni_el_puntaje():
    """Misma sesión, mismo log: una entrega a los 5 minutos y otra a los 85. Las métricas de
    tiempo difieren; lo que recibe el juez, las señales y el puntaje fusionado son idénticos."""
    resultados = []
    for minutos in (5, 85):
        reloj = Reloj()
        s = _sesion(reloj)
        codigo = (EXERCISES_DIR / s.state.exercise_id / "reference_solution.py").read_text(encoding="utf-8")
        s.save_code(codigo, source="ia")
        s.run_public_tests()
        # El log queda con los mismos ts en ambas corridas; solo cambia el instante de entrega.
        reloj.avanzar(minutes=minutos)
        s.submit()
        resultados.append((s.metrics(), *_cerrar(s)))
    (m1, senales1, puntaje1, juez1), (m2, senales2, puntaje2, juez2) = resultados
    assert m1["tiempo_usado_s"] == 300.0 and m2["tiempo_usado_s"] == 5100.0
    assert senales1 == senales2 and puntaje1 == puntaje2
    assert juez1 == juez2  # el juez recibe exactamente lo mismo
    enviado = json.dumps(juez1, ensure_ascii=False)
    for campo in CAMPOS_TIEMPO:
        assert campo not in enviado, campo


def test_con_y_sin_eventos_de_tiempo_s1_s2_s3_y_puntaje_son_iguales():
    """run_session (el camino de B2) con el mismo log, con y sin `time_start`/`time_expired`."""
    base = demo_events()
    ts = base[0].ts
    con_tiempo = [
        InteractionEvent(ts=ts, kind="time_start", payload={"limit_s": 5400}),
        *base,
        InteractionEvent(ts=ts + timedelta(minutes=90), kind="time_expired",
                         payload={"deadline": (ts + timedelta(minutes=90)).isoformat()}),
    ]
    codigo = (EXERCISES_DIR / "EJ-001" / "reference_solution.py").read_text(encoding="utf-8")
    estados = [
        run_session(
            session_id="s-b2", raw_cv=DEMO_CV, final_code=codigo, events=events,
            answers=DEMO_ANSWERS, llm=FakeLLM(), models=MODELOS, use_docker=False,
            use_ner=False, runs_dir=None,
        )
        for events in (base, con_tiempo)
    ]
    sin, con = estados
    assert (sin.signals.s1, sin.signals.s2, sin.signals.s3) == (con.signals.s1, con.signals.s2, con.signals.s3)
    assert sin.signals.s1_desglose == con.signals.s1_desglose
    assert sin.final_score == con.final_score
    assert interaction_metrics(con_tiempo).entrega_automatica is True
    assert interaction_metrics(base).tiempo_usado_s is None


def test_el_juez_de_s2_no_ve_los_eventos_de_tiempo():
    from nomos.agents.judge import score_s2
    from nomos.orchestrator.demo import FakeLLM

    evento = {"ts": "2026-10-01T09:00:00+00:00", "kind": "prompt", "payload": {"text": "hola"}}
    tiempo = [
        {"ts": "2026-10-01T09:00:00+00:00", "kind": "time_start", "payload": {"limit_s": 5400}},
        {"ts": "2026-10-01T10:31:00+00:00", "kind": "time_expired",
         "payload": {"deadline": "2026-10-01T10:30:00+00:00"}},
    ]
    enviado = []
    for events in ([evento], [tiempo[0], evento, tiempo[1]]):
        llm = FakeLLM()
        score_s2(events, llm=llm, model="falso", session_id="s", use_ner=False)
        enviado.append(llm.calls[-1]["messages"])
    assert enviado[0] == enviado[1]
    assert "time_" not in str(enviado[1])
