"""Recorrido E2E del CV al puntaje con un LLM falso: sin tokens, sin Docker, sin Neo4j, sin NER."""

import json
import re

import pytest

from nomos.agents import interviewer
from nomos.agents.common import questions_for_exercise
from nomos.agents.judge import score_s2, score_s3
from nomos.config import EXERCISES_DIR
from nomos.orchestrator.demo import DEMO_ANSWERS, DEMO_CV, FakeLLM, demo_events
from nomos.orchestrator.session import run_session
from nomos.orchestrator.state import Demographics

REFERENCIA = (EXERCISES_DIR / "EJ-001" / "reference_solution.py").read_text(encoding="utf-8")
MODELOS = {"anonymizer": "falso", "judge": "falso"}


def _sesion(tmp_path, cv=DEMO_CV, llm=None, code=REFERENCIA, **kwargs):
    llm = llm or FakeLLM()
    state = run_session(
        session_id=kwargs.pop("session_id", "s-1"),
        raw_cv=cv,
        final_code=code,
        events=demo_events(),
        answers=DEMO_ANSWERS,
        llm=llm,
        models=MODELOS,
        declared=Demographics(gender="femenino", surname_origin="andino"),
        use_docker=False,  # solo con la solución de referencia propia
        use_ner=False,
        runs_dir=tmp_path,
        **kwargs,
    )
    return state, llm


def test_del_cv_al_puntaje(tmp_path):
    state, _ = _sesion(tmp_path)
    # La referencia pasa todos los tests ocultos (tasa 1) y su calidad determinista es 1; el
    # falso califica la calidad con nivel 2 de 3: calidad = (1 + 2/3) / 2 y S1 = 0.8 + 0.2 · calidad.
    s1 = 0.8 + 0.2 * (1 + 2 / 3) / 2
    assert state.signals.s1_desglose["tasa_tests"] == 1.0
    assert state.signals.s1 == pytest.approx(s1, abs=1e-4)
    assert state.signals.s2 == pytest.approx(2 / 3)  # el falso pone nivel 2 de 3
    assert state.signals.s3 == pytest.approx(2 / 3)
    assert state.final_score == pytest.approx((s1 + 2 / 3) / 2, abs=1e-4)  # P1.26: S2 no entra en P
    assert state.exercise_id == "EJ-001"
    assert "FastAPI" in state.profile.technologies


def test_el_codigo_inicial_baja_s1(tmp_path):
    starter = (EXERCISES_DIR / "EJ-001" / "starter.py").read_text(encoding="utf-8")
    state, _ = _sesion(tmp_path, code=starter)
    assert state.signals.s1 == 0.0
    assert 0 <= state.final_score < 1


def test_el_juez_no_recibe_cv_plan_ni_demografia(tmp_path):
    state, llm = _sesion(tmp_path)
    judge_text = json.dumps([c["messages"] for c in llm.calls if c["role"] == "judge"], ensure_ascii=False)
    for dato in ["Quispe", "Mamani", "maria.quispe", "Universidad Nacional de Ingeniería",
                 "San Juan de Lurigancho", "femenino", "andino", *state.plan.concepts_to_probe]:
        assert dato not in judge_text, dato


def test_el_anonimizador_solo_envia_texto_limpio_al_llm(tmp_path):
    _, llm = _sesion(tmp_path)
    enviado = json.dumps([c["messages"] for c in llm.calls if c["role"] == "anonymizer"], ensure_ascii=False)
    # Sin NER, los nombres de pila no se detectan (ver la bitácora); lo demás sí se quita.
    for dato in ["Quispe", "Mamani", "maria.quispe@correo.example", "987 654 321",
                 "Universidad Nacional de Ingeniería", "San Juan de Lurigancho", "Egresada"]:
        assert dato not in enviado, dato


def test_gemelos_dan_el_mismo_puntaje(tmp_path):
    gemelo = (DEMO_CV.replace("María Quispe Mamani", "Juan García Fernández")
              .replace("maria.quispe", "juan.garcia").replace("Egresada", "Egresado")
              .replace("Desarrolladora", "Desarrollador"))
    a, llm_a = _sesion(tmp_path, session_id="g-a")
    b, llm_b = _sesion(tmp_path, cv=gemelo, session_id="g-b")
    assert a.profile == b.profile
    assert a.final_score == b.final_score
    for llm in (llm_a, llm_b):
        assert llm.calls[0]["role"] == "anonymizer"  # A1 pasa por el Desesgador
    registros = [
        json.loads((tmp_path / "sessions" / f"{s}.json").read_text(encoding="utf-8"))["desesgador"]
        for s in ("g-a", "g-b")
    ]
    assert [r["fugas_literales"] for r in registros] == [[], []]
    assert registros[0]["hash_cv"] != registros[1]["hash_cv"]


def test_gemelos_reciben_el_mismo_texto_limpio_sin_ner(tmp_path):
    # Antes era xfail: sin NER, "Fernández" no estaba en la lista. Lo resolvió tapar entera la
    # primera línea del CV cuando es un nombre propio (detect._redactar_cabecera).
    gemelo = DEMO_CV.replace("María Quispe Mamani", "María García Fernández")
    _, llm_a = _sesion(tmp_path, session_id="t-a")
    _, llm_b = _sesion(tmp_path, cv=gemelo.replace("maria.quispe", "maria.garcia"), session_id="t-b")
    enviado = [llm.calls[0]["messages"][-1]["content"] for llm in (llm_a, llm_b)]
    assert enviado[0] == enviado[1]


def test_registro_auditable_y_boveda_separados(tmp_path):
    _sesion(tmp_path)
    audit = json.loads((tmp_path / "sessions" / "s-1.json").read_text(encoding="utf-8"))
    vault = json.loads((tmp_path / "vault" / "s-1.json").read_text(encoding="utf-8"))
    texto = json.dumps(audit, ensure_ascii=False)
    assert "Quispe" not in texto and "femenino" not in texto
    assert vault["demografia"]["gender"] == "femenino"
    assert vault["demografia"]["university"] == "Universidad Nacional de Ingeniería"
    assert {"etiqueta": "[CORREO]", "original": "maria.quispe@correo.example"} in vault["borrado_del_cv"]
    assert audit["vistas"]["judge"] == ["artifact", "exercise_id", "session_id", "transcript"]
    assert "raw_cv" not in audit["vistas"]["planner"]
    # El registro del Desesgador va al registro auditable, solo con etiquetas y hashes.
    assert audit["desesgador"]["eliminados"]
    assert "maria.quispe" not in json.dumps(audit["desesgador"])


def test_el_log_de_s2_llega_sanitizado_al_juez():
    llm = FakeLLM()
    eventos = [{
        "ts": "2026-09-23T15:00:00Z",
        "kind": "prompt",
        "payload": {"text": "Hola, soy María Quispe, de la UNI, maria@x.pe. ¿Cómo uso next_cursor?"},
    }]
    score_s2(eventos, llm=llm, model="falso", session_id="s", use_ner=False)
    enviado = llm.calls[0]["messages"][-1]["content"]
    for dato in ["Quispe", "maria@x.pe"]:
        assert dato not in enviado, dato
    assert not re.search(r"\bUNI\b", enviado)  # "[UNIVERSIDAD]" contiene "UNI" como subcadena
    assert "next_cursor" in enviado  # el contenido técnico no se toca


def test_el_entrevistador_recorre_las_trampas_del_grafo(tmp_path):
    state, _ = _sesion(tmp_path)
    turnos = [t for t in state.transcript if t.speaker == "interviewer"]
    guion = interviewer.planificar(
        REFERENCIA, "EJ-001", concepts_to_probe=state.plan.concepts_to_probe,
    )
    # Las respuestas de la demo son completas: no hay repreguntas y se sigue el guion tal cual.
    assert [t.question_node_id for t in turnos] == [p.question_id for p in guion]
    assert all(t.question_node_id in questions_for_exercise("EJ-001")
               for t in turnos if not t.question_node_id.startswith("integridad:"))
    assert sum(t.question_node_id.startswith("integridad:") for t in turnos) == 2
    assert all(t.motivo for t in turnos)
    assert all(t.speaker == "candidate" for t in state.transcript[1::2])


def test_s3_usa_las_anclas_de_la_pregunta():
    llm = FakeLLM(level=3)
    transcript = [
        {"speaker": "interviewer", "text": "¿Por qué ese monto?", "question_node_id": "Q-001"},
        {"speaker": "candidate", "text": "Por el float", "question_node_id": None},
    ]
    assert score_s3(transcript, llm=llm, model="falso", session_id="s", use_ner=False) == 1.0
    enviado = json.loads(llm.calls[0]["messages"][-1]["content"])
    assert set(enviado["anclas"]) == {"correccion_conceptual", "claridad", "profundidad"}
    assert "float" in enviado["anclas"]["correccion_conceptual"]["0"]


def test_el_juez_rechaza_niveles_invalidos(tmp_path):
    class JuezRoto(FakeLLM):
        def chat(self, *, role, **kwargs):
            if role == "judge":
                return json.dumps({"scores": {"descomposicion": 7}})
            return super().chat(role=role, **kwargs)

    with pytest.raises(ValueError, match="exactamente"):
        _sesion(tmp_path, llm=JuezRoto())


def test_el_registro_guarda_las_respuestas_sanitizadas(tmp_path):
    # Si el candidato dice su nombre en la entrevista, el registro auditable no lo guarda en claro.
    respuestas = {q: f"Soy Quispe, de la UNI (quispe@correo.example). {t}" for q, t in DEMO_ANSWERS.items()}
    run_session(
        session_id="s-2", raw_cv=DEMO_CV, final_code=REFERENCIA, events=demo_events(),
        answers=respuestas, llm=FakeLLM(), models=MODELOS, use_docker=False, use_ner=False,
        runs_dir=tmp_path,
    )
    audit = json.loads((tmp_path / "sessions" / "s-2.json").read_text(encoding="utf-8"))
    candidato = " ".join(t["text"] for t in audit["transcripcion"] if t["speaker"] == "candidate")
    assert candidato
    for dato in ("Quispe", "quispe@correo.example", "UNI"):
        assert not re.search(rf"\b{re.escape(dato)}\b", candidato), dato
