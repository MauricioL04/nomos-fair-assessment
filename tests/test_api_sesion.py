"""Sesión completa por HTTP con un LLM falso: sin tokens, sin Docker, sin Neo4j, sin NER."""

import json

import pytest
from fastapi.testclient import TestClient

from nomos.agents.interviewer import MAX_REPREGUNTAS, N_QUESTIONS
from nomos.api.main import app
from nomos.api.sessions import InMemoryStore, Runtime, get_runtime, get_store
from nomos.config import EXERCISES_DIR
from nomos.orchestrator.demo import DEMO_CV, FakeLLM

REFERENCIA = (EXERCISES_DIR / "EJ-001" / "reference_solution.py").read_text(encoding="utf-8")
CLAVE = {"X-Evaluador-Clave": "clave-de-prueba"}
# Lo que identifica a la persona del CV de la demo: nunca vuelve al candidato ni llega a A3.
IDENTIDAD = ("Quispe", "maria.quispe", "987 654 321", "San Juan de Lurigancho",
             "Universidad Nacional de Ingeniería", "femenino", "andino")


@pytest.fixture
def entorno(tmp_path):
    llm = FakeLLM()
    store = InMemoryStore()
    runtime = Runtime(
        llm=llm,
        models={"anonymizer": "falso", "assistant": "falso", "judge": "falso"},
        evaluator_key="clave-de-prueba",
        use_docker=False,  # solo con la solución de referencia propia
        use_ner=False,
        runs_dir=tmp_path,
    )
    app.dependency_overrides[get_runtime] = lambda: runtime
    app.dependency_overrides[get_store] = lambda: store
    yield TestClient(app), llm, store, tmp_path
    app.dependency_overrides.clear()


def _crear(client):
    r = client.post("/sesiones", json={
        "consentimiento": True, "cv": DEMO_CV, "demografia": {"gender": "femenino", "surname_origin": "andino"},
    })
    assert r.status_code == 201
    # El candidato manda su token en cada petición de su sesión.
    client.headers["X-Sesion-Token"] = r.json()["token"]
    return r


def test_recorrido_completo_por_http(entorno):
    client, _, _, runs = entorno
    candidato = []  # todo lo que recibe el candidato

    r = _crear(client)
    # P2.17: el token es aleatorio y a veces contiene «s1»; no es un dato filtrado.
    candidato.append(r.text.replace(r.json()["token"], "<token>"))
    sid = r.json()["session_id"]
    assert set(r.json()) == {"session_id", "token", "enunciado", "codigo_inicial", "segundos_restantes",
                             "camara_ofrecida"}
    assert r.json()["camara_ofrecida"] is False  # sin INTEGRIDAD_CAMARA no se ofrece
    assert r.json()["segundos_restantes"] is None  # este entorno no tiene límite de tiempo
    assert "Andes Retail" in r.json()["enunciado"]

    r = client.post(f"/sesiones/{sid}/asistente", json={"texto": "¿Cómo pagino con cursor?"})
    candidato.append(r.text)
    assert r.json()["texto"].startswith("Puedes seguir")

    assert client.put(f"/sesiones/{sid}/codigo", json={"codigo": REFERENCIA, "origen": "ia"}).status_code == 204
    r = client.post(f"/sesiones/{sid}/tests")
    candidato.append(r.text)
    assert r.json() == {"pasados": 2, "total": 2, "fallidos": [], "invalid_reason": None,
                        "primer_fallo": None}

    r = client.post(f"/sesiones/{sid}/entregar")
    candidato.append(r.text)
    preguntas = 0
    while (pregunta := r.json()["pregunta"]) is not None:
        preguntas += 1
        assert pregunta
        r = client.post(f"/sesiones/{sid}/respuestas", json={"texto": "Sigo el cursor y comparo instantes."})
        candidato.append(r.text)
    # N preguntas + 1 de autoría y 2 de integridad; la respuesta corta puede sumar
    # repreguntas hasta el límite de A4.
    assert N_QUESTIONS + 3 <= preguntas <= N_QUESTIONS + 3 + MAX_REPREGUNTAS

    r = client.post(f"/evaluador/sesiones/{sid}/cerrar", headers=CLAVE)
    assert r.status_code == 200
    resultado = r.json()
    # Tasa 1 con la referencia; la rúbrica de calidad deja S1 un poco por debajo de 1.
    assert 0.8 < resultado["s1"] <= 1.0 and 0 <= resultado["puntaje"] <= 1
    assert resultado["metricas_interaccion"]["prompts"] == 1
    assert resultado["metricas_interaccion"]["aceptaciones_verificadas"] == 1

    # El candidato nunca recibe su puntaje, su identidad ni la bóveda.
    todo = " ".join(candidato)
    for dato in ("puntaje", "s1", "senales", *IDENTIDAD):
        assert dato not in todo, dato

    # El registro auditable queda sin identidad y con las métricas; la bóveda aparte.
    audit = json.loads((runs / "sessions" / f"{sid}.json").read_text(encoding="utf-8"))
    vault = json.loads((runs / "vault" / f"{sid}.json").read_text(encoding="utf-8"))
    assert audit["metricas_interaccion"]["aceptadas"] == 1
    assert "Quispe" not in json.dumps(audit, ensure_ascii=False)
    assert vault["demografia"]["gender"] == "femenino"
    assert audit["vistas"]["assistant"] == ["artifact", "exercise_id", "session_id"]


def test_el_asistente_nunca_recibe_cv_ni_demografia(entorno):
    client, llm, _, _ = entorno
    sid = _crear(client).json()["session_id"]
    client.post(f"/sesiones/{sid}/asistente", json={"texto": "Ayúdame con el ejercicio"})
    client.post(f"/sesiones/{sid}/asistente", json={"texto": "¿Y los reintentos?"})
    enviado = json.dumps([c for c in llm.calls if c["role"] == "assistant"], ensure_ascii=False)
    assert enviado.count('"role": "assistant"') >= 2
    for dato in IDENTIDAD:
        assert dato not in enviado, dato


def test_el_log_registra_cada_evento(entorno):
    client, _, store, _ = entorno
    sid = _crear(client).json()["session_id"]
    client.post(f"/sesiones/{sid}/asistente", json={"texto": "hola"})
    client.post(f"/sesiones/{sid}/sugerencia/rechazar")
    client.put(f"/sesiones/{sid}/codigo", json={"codigo": "import time\n"})
    client.post(f"/sesiones/{sid}/tests")
    kinds = [e.kind for e in store.get(sid).state.artifact.events]
    assert kinds == ["time_start", "prompt", "suggestion", "reject", "edit", "run_tests"]


def test_despues_de_entregar_el_codigo_queda_congelado(entorno):
    client, _, _, _ = entorno
    sid = _crear(client).json()["session_id"]
    client.post(f"/sesiones/{sid}/entregar")
    assert client.put(f"/sesiones/{sid}/codigo", json={"codigo": "x = 1"}).status_code == 409
    assert client.post(f"/sesiones/{sid}/asistente", json={"texto": "hola"}).status_code == 409


def test_el_evaluador_necesita_su_clave_y_una_entrevista_terminada(entorno):
    client, _, _, _ = entorno
    sid = _crear(client).json()["session_id"]
    assert client.post(f"/evaluador/sesiones/{sid}/cerrar").status_code == 403
    assert client.post(f"/evaluador/sesiones/{sid}/cerrar", headers={"X-Evaluador-Clave": "otra"}).status_code == 403
    assert client.post(f"/evaluador/sesiones/{sid}/cerrar", headers=CLAVE).status_code == 409


def test_sesion_inexistente(entorno):
    client, _, _, _ = entorno
    assert client.post("/sesiones/no-existe/tests").status_code == 404


def test_sin_clave_configurada_el_evaluador_queda_cerrado(entorno, tmp_path):
    client, llm, _, _ = entorno
    app.dependency_overrides[get_runtime] = lambda: Runtime(llm=llm, models={}, evaluator_key="")
    assert client.post("/evaluador/sesiones/x/cerrar", headers={"X-Evaluador-Clave": ""}).status_code == 403
