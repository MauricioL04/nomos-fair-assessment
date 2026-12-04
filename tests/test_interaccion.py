"""Métricas deterministas del log de interacción (insumo de S2) y el asistente A3."""

from datetime import UTC, datetime

from nomos.agents.assistant import respond
from nomos.config import EXERCISES_DIR
from nomos.orchestrator.demo import FakeLLM
from nomos.orchestrator.live import _diff_sizes
from nomos.orchestrator.state import InteractionEvent
from nomos.scoring.interaction_metrics import interaction_metrics

T = datetime(2026, 9, 23, 15, 0, tzinfo=UTC)


def _e(kind, **payload):
    return InteractionEvent(ts=T, kind=kind, payload=payload)


def test_log_vacio():
    m = interaction_metrics([])
    assert m.prompts == 0 and m.proporcion_codigo_ia is None and m.tasa_aceptacion is None


def test_cuenta_proporcion_de_codigo_ia_y_verificacion():
    events = [
        _e("prompt", text="¿cómo pagino?"),
        _e("suggestion", text="while cursor: ..."),
        _e("accept", chars=300),
        _e("run_tests", passed=2, total=2),  # verifica lo aceptado
        _e("prompt", text="¿y el 429?"),
        _e("suggestion", text="sleep(retry_after)"),
        _e("accept", chars=100),  # no la prueba antes de volver a preguntar
        _e("prompt", text="¿otra cosa?"),
        _e("suggestion", text="..."),
        _e("reject"),
        _e("edit", inserted=100),
    ]
    m = interaction_metrics(events)
    assert (m.prompts, m.sugerencias, m.aceptadas, m.rechazadas, m.ejecuciones_tests) == (3, 3, 2, 1, 1)
    assert m.proporcion_codigo_ia == 0.8  # 400 pegados / (400 + 100 escritos)
    assert m.aceptaciones_verificadas == 1
    assert m.tasa_aceptacion == 0.667


def test_todo_escrito_a_mano():
    m = interaction_metrics([_e("edit", inserted=50), _e("run_tests", passed=1, total=2)])
    assert m.proporcion_codigo_ia == 0.0 and m.aceptaciones_verificadas == 0


def test_diff_cuenta_insertados_y_borrados():
    assert _diff_sizes("abc", "abXc") == (1, 0)
    assert _diff_sizes("abc", "ac") == (0, 1)
    assert _diff_sizes("", "hola") == (4, 0)


def test_el_asistente_ve_enunciado_codigo_e_historial_pero_no_identidad():
    llm = FakeLLM()
    view = {
        "session_id": "s-1",
        "exercise_id": "EJ-001",
        "artifact": {
            "final_code": "def fetch_all_orders(client, sleep=None):\n    return []\n",
            "events": [
                {"kind": "prompt", "payload": {"text": "primera pregunta"}},
                {"kind": "suggestion", "payload": {"text": "primera respuesta"}},
            ],
        },
    }
    events = respond(view, "¿qué hago con el 429?", llm=llm, model="falso", exercises_dir=EXERCISES_DIR)
    assert [e.kind for e in events] == ["prompt", "suggestion"]
    assert events[1].payload["text"].startswith("Puedes seguir")
    messages = llm.calls[0]["messages"]
    assert llm.calls[0]["role"] == "assistant"
    assert "Andes Retail" in messages[0]["content"]  # enunciado
    assert [m["content"] for m in messages[1:3]] == ["primera pregunta", "primera respuesta"]
    assert "return []" in messages[-1]["content"]  # código actual
