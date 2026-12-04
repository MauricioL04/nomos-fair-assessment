"""Extremos del puntaje de la demo (DemoLLM): P ∈ [0, 1], el peor caso da 0 y el mejor da 1.

Regresión del piso de ~0,3: un candidato que no hace nada útil (saluda a la IA, corre los tests
del código inicial y responde "no sé" o algo sin relación) sacaba S2 = 1 y S3 = 1/3.
Se comprueba por los dos caminos de la demo: consola (`run_session`) y API (`NOMOS_DEMO`).
"""

from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient

from nomos.agents.common import anchors_for_question
from nomos.api.main import app
from nomos.api.sessions import InMemoryStore, Runtime, get_runtime, get_store
from nomos.config import EXERCISES_DIR
from nomos.orchestrator.demo import DEMO_CV, DemoLLM, demo_events
from nomos.orchestrator.session import run_session
from nomos.orchestrator.state import InteractionEvent

REF = (EXERCISES_DIR / "EJ-001" / "reference_solution.py").read_text(encoding="utf-8")
T = datetime(2026, 9, 23, 15, 0, tzinfo=UTC)
HOLA = InteractionEvent(ts=T, kind="prompt", payload={"text": "hola"})
TESTS_FALLAN = InteractionEvent(ts=T, kind="run_tests", payload={"passed": 0, "total": 2})
# Respuesta ideal a cada pregunta del grafo: sus anclas de nivel 2 y 3. La de Q-008 dice
# "no se construye": no es un "no sé".
IDEALES = {
    q: f"{anclas[2]} {anclas[3]}"
    for q in (f"Q-{i:03d}" for i in range(1, 30))
    if (anclas := anchors_for_question(q).get("correccion_conceptual"))
}
# Con REF, Q-003 llega como pregunta de autoría (cita la línea 78) y se califica con las anclas
# generales (P1.22, F3-AGE-07): la respuesta ideal explica esa línea.
IDEALES["Q-003"] += " Esa línea compara current con _parse_datetime para quedarse con la más reciente."
IRRELEVANTES = ["", "no sé", "No se, la verdad", "asdf", "me gusta el fútbol", "jajaja ok"]


class Igual(dict):
    """La misma respuesta para cualquier pregunta."""

    def __init__(self, texto: str) -> None:
        super().__init__()
        self.texto = texto

    def get(self, key, default=None):
        return self.texto


def _consola(code, events, answers):
    st = run_session(
        session_id="extremos", raw_cv=DEMO_CV, final_code=code, events=events, answers=answers,
        llm=DemoLLM(), models={"anonymizer": "simulado", "judge": "simulado"},
        use_docker=False, use_ner=False, runs_dir=None,
    )
    s = st.signals
    return s.s1, s.s2, s.s3, st.final_score


# Peor caso base (código vacío, sin log, sin respuesta); cada fila cambia un solo eje.
PEORES = {
    "base": ("", [], ""),
    "sintaxis": ("def f(:", [], ""),
    "prompt_hola": ("", [HOLA], ""),
    "hola_y_tests_fallan": ("", [HOLA, TESTS_FALLAN], ""),
    **{f"resp_{nombre}": ("", [], r) for nombre, r in zip(
        ("no_se", "no_se_sin_tilde", "asdf", "futbol", "jajaja"), IRRELEVANTES[1:], strict=True)},
}


@pytest.mark.parametrize(("code", "events", "respuesta"), PEORES.values(), ids=PEORES.keys())
def test_consola_peor_caso_da_cero(code, events, respuesta):
    # Sin una decisión sobre código de A3, S2 no aplica (P1.15).
    assert _consola(code, events, Igual(respuesta)) == (0, None, 0, 0)


def test_consola_acepta_codigo_sin_verificar_da_cero():
    """Con S2 activo (una decisión sobre código), aceptar sin verificar sigue dando S2 = 0."""
    sugerencia = InteractionEvent(ts=T, kind="suggestion", payload={"text": "```python\npass\n```"})
    acepta = InteractionEvent(ts=T, kind="accept", payload={"chars": 4})
    assert _consola("", [HOLA, sugerencia, acepta, TESTS_FALLAN], Igual("asdf")) == (0, 0, 0, 0)


# Mezclas entre el peor y el mejor caso: todo debe quedar en [0, 1].
MEZCLAS = {
    "referencia_sin_log_basura": (REF, [], Igual("asdf")),
    "referencia_hola_tests_fallan": (REF, [HOLA, TESTS_FALLAN], Igual("asdf")),
    "sintaxis_log_demo_ideales": ("def f(:", demo_events(), IDEALES),
    "vacio_sin_log_ideales": ("", [], IDEALES),
}


@pytest.mark.parametrize(("code", "events", "answers"), MEZCLAS.values(), ids=MEZCLAS.keys())
def test_consola_todo_en_rango(code, events, answers):
    assert all(0 <= x <= 1 for x in _consola(code, events, answers) if x is not None)


def test_consola_mejor_caso_da_uno():
    s1, s2, s3, p = _consola(REF, demo_events(), IDEALES)
    assert (s1, s2, s3) == (1, 1, 1)
    assert p == pytest.approx(1)


@pytest.fixture
def api(tmp_path):
    runtime = Runtime(llm=DemoLLM(), models={"anonymizer": "s", "assistant": "s", "judge": "s"},
                      evaluator_key="demo", use_docker=False, use_ner=False, runs_dir=tmp_path)
    app.dependency_overrides[get_runtime] = lambda: runtime
    store = InMemoryStore()
    app.dependency_overrides[get_store] = lambda: store
    yield TestClient(app)
    app.dependency_overrides.clear()


def _por_api(client, *, prompt, tests, respuesta):
    r = client.post("/sesiones", json={"consentimiento": True, "cv": DEMO_CV})
    sid = r.json()["session_id"]
    client.headers["X-Sesion-Token"] = r.json()["token"]
    if prompt:
        client.post(f"/sesiones/{sid}/asistente", json={"texto": prompt})
    if tests:  # tests públicos sobre el código inicial, sin tocarlo
        client.post(f"/sesiones/{sid}/tests")
    pregunta = client.post(f"/sesiones/{sid}/entregar").json()["pregunta"]
    while pregunta is not None:
        pregunta = client.post(f"/sesiones/{sid}/respuestas", json={"texto": respuesta}).json()["pregunta"]
    return client.post(f"/evaluador/sesiones/{sid}/cerrar", headers={"X-Evaluador-Clave": "demo"}).json()


@pytest.mark.parametrize("respuesta", ["no sé", "asdf", "me gusta el fútbol"],
                         ids=["no_se", "asdf", "futbol"])
@pytest.mark.parametrize(("prompt", "tests"), [(None, False), ("hola", False), ("hola", True)],
                         ids=["nada", "hola", "hola_y_tests"])
def test_api_peor_caso_da_cero(api, prompt, tests, respuesta):
    res = _por_api(api, prompt=prompt, tests=tests, respuesta=respuesta)
    assert (res["s1"], res["s2"], res["s3"], res["puntaje"]) == (0, None, 0, 0)


def _s3(texto, pregunta="¿Qué haces ante un 429?"):
    from nomos.agents.judge import score_s3

    return score_s3([
        {"speaker": "interviewer", "text": pregunta, "question_node_id": "Q-002"},
        {"speaker": "candidate", "text": texto}],
        llm=DemoLLM(), model="simulado", session_id="demo", use_ner=False)


def test_demo_conserva_el_orden_de_respuestas():
    """Una respuesta con el mecanismo puntúa más que una a medias, y esta más que una ajena."""
    completa = "Espero lo que indica Retry-After, repito la misma página y desisto tras 5 intentos."
    assert _s3(completa) > _s3("Espero un rato y reintento") > _s3("me gusta el fútbol") == 0


def test_respuesta_incorrecta_del_ancla_0_puntua_menos_que_la_ideal():
    """Las anclas de nivel 0 y 1 describen respuestas malas: no son vocabulario que sume."""
    pregunta = "Si la API responde 429 varias veces seguidas, ¿qué hace tu código y por qué?"
    incorrecta = _s3("Reintento de inmediato, sin esperar nada.", pregunta)
    assert incorrecta < _s3(IDEALES["Q-002"], pregunta) == 1
