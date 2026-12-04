"""Auditoría de la nota: desglose de S2 y S3, huella de cada llamada y la explicación legible."""

import json

import pytest
from fastapi.testclient import TestClient

from nomos.agents.judge import S2_CRITERIA, judge
from nomos.api.main import app
from nomos.api.sessions import InMemoryStore, Runtime, get_runtime, get_store
from nomos.explicacion import explicar
from nomos.llm.client import LLMClient
from nomos.llm.huella import huella_llamada
from nomos.orchestrator.demo import DEMO_CV, FakeLLM
from nomos.orchestrator.live import LiveSession

CLAVE = {"X-Evaluador-Clave": "clave-de-prueba"}
MODELOS = dict.fromkeys(("anonymizer", "assistant", "judge"), "falso")


def _sesion_cerrada(tmp_path, llm=None, **kw) -> LiveSession:
    s = LiveSession("t-audit", llm=llm or FakeLLM(), models=MODELOS, use_docker=False, use_ner=False,
                    runs_dir=tmp_path, **kw)
    s.start(DEMO_CV)
    s.ask_assistant("¿Cómo pagino?")
    s.reject_suggestion()  # una decisión sobre código: S2 aplica (P1.15)
    pregunta = s.submit()
    while pregunta is not None:
        pregunta = s.answer("Sigo el cursor y comparo instantes, no texto.")
    s.close()
    return s


def test_la_huella_es_la_clave_de_la_cache():
    mensajes = [{"role": "system", "content": "x"}, {"role": "user", "content": "y"}]
    assert huella_llamada("m", mensajes, True) == LLMClient._cache_key("m", mensajes, True, 0.0, 0)


def test_las_senales_traen_el_desglose_de_s2_y_s3(tmp_path):
    s = _sesion_cerrada(tmp_path)
    sen = s.state.signals
    assert set(sen.s2_desglose["criterios"]) == set(S2_CRITERIA)
    assert all(v["nivel"] == 2 and v["evidencia"] is None for v in sen.s2_desglose["criterios"].values())
    preguntas = sen.s3_desglose["preguntas"]
    assert len(preguntas) == sum(t.speaker == "candidate" for t in s.state.transcript)
    assert sen.s3 == pytest.approx(sum(q["puntaje"] for q in preguntas) / len(preguntas), abs=1e-3)
    # Cada nota se enlaza con su llamada: rol, modelo y huella de 64 caracteres.
    for ll in [sen.s2_desglose["llamada"], sen.s1_desglose["llamada_calidad"],
               *(q["llamada"] for q in preguntas)]:
        assert ll["rol"] == "judge" and ll["modelo"] == "falso" and len(ll["huella"]) == 64
    # El registro auditable en disco guarda el desglose.
    registro = json.loads((tmp_path / "sessions" / "t-audit.json").read_text(encoding="utf-8"))
    assert registro["senales"]["s2_desglose"]["criterios"]
    assert "Quispe" not in json.dumps(registro, ensure_ascii=False)


def test_la_evidencia_se_pide_solo_si_se_activa(tmp_path):
    from nomos.orchestrator.state import Agent

    llm = FakeLLM()
    s = _sesion_cerrada(tmp_path, llm=llm)  # cierre normal: evidencia apagada por defecto
    pedidos = [c["messages"][0]["content"] for c in llm.calls if c["role"] == "judge"]
    assert pedidos and not any('"evidencia"' in p for p in pedidos)
    # Con la opción activada, el juez da una cita por criterio y queda en el desglose.
    sen = judge(s._view(Agent.JUDGE), llm=llm, model="falso", use_docker=False, use_ner=False,
                evidencia=True)
    assert sen.s2_desglose["criterios"]["deteccion"]["evidencia"] == "cita de prueba para deteccion"
    assert all(v["evidencia"] for q in sen.s3_desglose["preguntas"] for v in q["criterios"].values())


def test_la_explicacion_cuenta_de_donde_sale_la_nota(tmp_path):
    s = _sesion_cerrada(tmp_path)
    md = explicar(s.audit_summary())
    for texto in ("P común", "S1 · Código", "S2 · Uso de la IA", "S3 · Entrevista",
                  "direccion", "Pregunta 1", "huella", "Qué vio el juez"):
        assert texto in md, texto
    for dato in ("Quispe", "femenino", "María"):
        assert dato not in md, dato


def test_explicacion_de_un_registro_viejo_o_sin_cerrar():
    assert "no tiene nota" in explicar({"session_id": "x"})
    viejo = {"session_id": "x", "senales": {"s1": 0.5, "s2": 0.5, "s3": 0.5}, "puntaje_final": 0.5}
    assert "Sin desglose" in explicar(viejo)


@pytest.fixture
def cliente(tmp_path):
    runtime = Runtime(llm=FakeLLM(), models=MODELOS, evaluator_key="clave-de-prueba",
                      use_docker=False, use_ner=False, runs_dir=tmp_path)
    app.dependency_overrides[get_runtime] = lambda: runtime
    store = InMemoryStore()
    app.dependency_overrides[get_store] = lambda: store
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_ruta_del_evaluador(cliente):
    r = cliente.post("/sesiones", json={"consentimiento": True, "cv": DEMO_CV})
    sid, tok = r.json()["session_id"], {"X-Sesion-Token": r.json()["token"]}
    assert cliente.get(f"/evaluador/sesiones/{sid}/explicacion").status_code == 403
    assert cliente.get(f"/evaluador/sesiones/{sid}/explicacion", headers=CLAVE).status_code == 409
    r = cliente.post(f"/sesiones/{sid}/entregar", headers=tok)
    while r.json()["pregunta"] is not None:
        r = cliente.post(f"/sesiones/{sid}/respuestas", json={"texto": "Sigo el cursor."}, headers=tok)
    assert cliente.post(f"/evaluador/sesiones/{sid}/cerrar", headers=CLAVE).status_code == 200
    r = cliente.get(f"/evaluador/sesiones/{sid}/explicacion", headers=CLAVE)
    assert r.status_code == 200 and "S3 · Entrevista" in r.json()["markdown"]
    # El token del candidato no abre la explicación: la nota no es para el candidato.
    assert cliente.get(f"/evaluador/sesiones/{sid}/explicacion", headers=tok).status_code == 403
