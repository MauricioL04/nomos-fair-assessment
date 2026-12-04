"""Control de alucinación del juez: toda cita que el LLM da como textual se busca, de forma
determinista, en lo que el juez vio. Si no está, se reintenta una vez y, si persiste, la nota
queda marcada como no verificada y la sesión va a revisión humana (sin tocar el nivel)."""

import json

import pytest
from fastapi.testclient import TestClient

from nomos.agents.judge import S2_CRITERIA, citas_no_verificadas, judge
from nomos.api.main import app
from nomos.api.sessions import InMemoryStore, Runtime, get_runtime, get_store
from nomos.orchestrator.demo import DEMO_CV, FakeLLM
from nomos.orchestrator.live import LiveSession
from nomos.orchestrator.state import Agent

MODELOS = dict.fromkeys(("anonymizer", "assistant", "judge"), "falso")
RESPUESTA = "Sigo el cursor y comparo instantes, no texto."


class CitaReal(FakeLLM):
    """Cita un trozo que sí está en lo que vio el juez (respuesta en S3, sugerencia de A3 en S2;
    desde P1.22 la cita de S2 también exige 3 palabras o 15 caracteres)."""

    def chat(self, *, role, model, messages, json_mode=False, session_id=None) -> str:
        data = json.loads(super().chat(role=role, model=model, messages=messages,
                                       json_mode=json_mode, session_id=session_id))
        if "evidencia" in data:
            cita = "comparo instantes" if "anclas" in messages[-1]["content"] else "Puedes seguir `next_cursor`"
            data["evidencia"] = dict.fromkeys(data["evidencia"], cita)
        return json.dumps(data)


def _vista_cerrada(tmp_path):
    s = LiveSession("t-ev", llm=FakeLLM(), models=MODELOS, use_docker=False, use_ner=False,
                    runs_dir=tmp_path)
    s.start(DEMO_CV)
    s.ask_assistant("¿Cómo pagino?")
    s.reject_suggestion()  # una decisión sobre código: S2 aplica (P1.15)
    pregunta = s.submit()
    while pregunta is not None:
        pregunta = s.answer(RESPUESTA)
    return s._view(Agent.JUDGE)


def test_cita_inventada_queda_no_verificada_reintenta_y_deriva(tmp_path):
    vista = _vista_cerrada(tmp_path)
    llm = FakeLLM()  # cita "cita de prueba para X": no está en la entrada
    sen = judge(vista, llm=llm, model="falso", use_docker=False, use_ner=False, evidencia=True)
    # El nivel no se baja en silencio: sigue el del juez.
    assert sen.s2 == pytest.approx(2 / 3)
    assert sorted(sen.s2_desglose["evidencia_no_verificada"]) == sorted(S2_CRITERIA)
    assert all(not c["evidencia_verificada"] for c in sen.s2_desglose["criterios"].values())
    # Se reintentó una vez con el error, y no más.
    s2_llamadas = [c for c in llm.calls if c["role"] == "judge" and "anclas" not in c["messages"][-1]["content"]]
    assert len(s2_llamadas) == 2 and "error_validacion" in s2_llamadas[1]["messages"][-1]["content"]
    v = sen.verificacion_evidencia
    assert v["revision_humana"] is True and v["citas"] > 0
    assert v["no_verificadas"] == v["citas"] and v["tasa_no_verificadas"] == 1.0


def test_cita_textual_se_verifica_sin_reintento(tmp_path):
    vista = _vista_cerrada(tmp_path)
    llm = CitaReal()
    sen = judge(vista, llm=llm, model="falso", use_docker=False, use_ner=False, evidencia=True)
    assert sen.verificacion_evidencia == {"citas": sen.verificacion_evidencia["citas"],
                                          "no_verificadas": 0, "tasa_no_verificadas": 0.0,
                                          "revision_humana": False}
    assert all(c["evidencia_verificada"] for q in sen.s3_desglose["preguntas"]
               for c in q["criterios"].values())
    assert not any("error_validacion" in c["messages"][-1]["content"] for c in llm.calls)


def test_sin_evidencia_pedida_no_hay_nada_que_verificar(tmp_path):
    sen = judge(_vista_cerrada(tmp_path), llm=FakeLLM(), model="falso", use_docker=False,
                use_ner=False, evidencia=False)
    assert sen.verificacion_evidencia is None


def test_reglas_de_la_cita():
    fuente = "Sigo el  cursor\ny comparo instantes, no texto."
    ok = {"a": "sigo el cursor y comparo", "b": "«Sigo el cursor» … no texto"}
    malas = {"c": "uso un cursor opaco", "d": "", "e": 3}
    assert citas_no_verificadas({"evidencia": ok | malas}, [*ok, *malas, "f"], fuente) == ["c", "d", "e", "f"]


def test_el_evaluador_ve_la_derivacion_a_revision_humana(tmp_path, monkeypatch):
    monkeypatch.setenv("JUEZ_EVIDENCIA", "1")
    runtime = Runtime(llm=FakeLLM(), models=MODELOS, evaluator_key="k", use_docker=False,
                      use_ner=False, runs_dir=tmp_path)
    store = InMemoryStore()
    app.dependency_overrides[get_runtime] = lambda: runtime
    app.dependency_overrides[get_store] = lambda: store
    try:
        c = TestClient(app)
        r = c.post("/sesiones", json={"consentimiento": True, "cv": DEMO_CV})
        sid, tok = r.json()["session_id"], {"X-Sesion-Token": r.json()["token"]}
        r = c.post(f"/sesiones/{sid}/entregar", headers=tok)
        while r.json()["pregunta"] is not None:
            r = c.post(f"/sesiones/{sid}/respuestas", json={"texto": RESPUESTA}, headers=tok)
        assert c.post(f"/evaluador/sesiones/{sid}/cerrar", headers={"X-Evaluador-Clave": "k"}).status_code == 200
        lista = c.get("/evaluador/sesiones", headers={"X-Evaluador-Clave": "k"}).json()
        assert [s["revision_humana"] for s in lista if s["session_id"] == sid] == [True]
    finally:
        app.dependency_overrides.clear()


# --- Decisión del 18/11: evidencia activa en el piloto real; A3 fijado a Haiku 5.5 -----------


@pytest.fixture
def runtime_real(tmp_path, monkeypatch):
    from nomos.api.sessions import get_runtime

    monkeypatch.chdir(tmp_path)  # sin .env
    for var, valor in {"LLM_API_KEY": "clave-falsa", "LLM_POLITICA_MODO": "bloquear",
                       "LLM_PERMITIDOS_PII": "proveedor/", "MODEL_ANONYMIZER": "proveedor/x",
                       "MODEL_ASSISTANT": "proveedor/x", "MODEL_JUDGE": "proveedor/x"}.items():
        monkeypatch.setenv(var, valor)
    monkeypatch.delenv("JUEZ_EVIDENCIA", raising=False)
    monkeypatch.setattr("nomos.debias.detect.ner_available", lambda: True)  # NER bloqueado en la PC
    get_runtime.cache_clear()
    yield get_runtime
    get_runtime.cache_clear()


def test_el_piloto_real_pide_evidencia_por_defecto(runtime_real, monkeypatch):
    assert runtime_real().juez_evidencia is True
    monkeypatch.setenv("JUEZ_EVIDENCIA", "0")  # apagarla sigue siendo posible, a propósito
    runtime_real.cache_clear()
    assert runtime_real().juez_evidencia is False


def test_la_demo_y_las_simulaciones_no_cambian(runtime_real, monkeypatch):
    from nomos.config import Settings

    monkeypatch.setenv("NOMOS_DEMO", "1")
    assert not runtime_real().juez_evidencia
    assert not Settings().juez_evidencia  # judge() directo y run_session: como antes


def test_runtime_con_evidencia_la_pasa_al_juez(tmp_path):
    s = LiveSession("t-rt", llm=FakeLLM(), models=MODELOS, use_docker=False, use_ner=False,
                    runs_dir=None, juez_evidencia=True)
    s.start(DEMO_CV)
    pregunta = s.submit()
    while pregunta is not None:
        pregunta = s.answer(RESPUESTA)
    assert s.close().signals.verificacion_evidencia["revision_humana"] is True
    assert "juez_evidencia" in Runtime(llm=FakeLLM(), models=MODELOS, evaluator_key="k").session_kwargs()


def test_el_asistente_queda_fijado_a_haiku():
    from nomos.config import Settings

    assert Settings(_env_file=None).model_assistant == "anthropic/claude-haiku-5.5"


def test_env_example_fija_haiku_y_evidencia():
    from pathlib import Path

    lineas = (Path(__file__).parents[1] / ".env.example").read_text(encoding="utf-8").splitlines()
    assert "MODEL_ASSISTANT=anthropic/claude-haiku-5.5" in lineas
    # Sin fijar (comentada): piloto sí, demo y simulaciones no. Un "=1" activo pagaba el juez de nuevo.
    assert not any(linea.startswith("JUEZ_EVIDENCIA=") for linea in lineas)
    assert any(linea.startswith("# JUEZ_EVIDENCIA=") for linea in lineas)


def test_juez_evidencia_vacia_queda_sin_fijar(monkeypatch):
    from nomos.config import Settings

    monkeypatch.setenv("JUEZ_EVIDENCIA", "")
    assert Settings(_env_file=None).juez_evidencia is None
    monkeypatch.setenv("JUEZ_EVIDENCIA", "0")
    assert Settings(_env_file=None).juez_evidencia is False


def test_cita_nula_solo_en_nivel_cero_y_minima_en_los_demas():
    fuente = "Sigo el cursor y comparo instantes, no texto."
    data = {"scores": {"a": 0, "b": 2, "c": 2, "d": 1, "e": 3},
            "evidencia": {"a": None, "b": None, "c": "cursor", "d": "comparo instantes",
                          "e": "sigo el cursor"}}
    assert citas_no_verificadas(data, list(data["scores"]), fuente, minima=True) == ["b", "c"]
    # Sin `minima` (S2) no cambia nada: la cita nula sigue siendo mala.
    assert citas_no_verificadas(data, list(data["scores"]), fuente) == ["a", "b"]


class CitaCorta(FakeLLM):
    """En S3 cita una palabra suelta que sí está en la respuesta: no basta para justificar."""

    def chat(self, *, role, model, messages, json_mode=False, session_id=None) -> str:
        data = json.loads(super().chat(role=role, model=model, messages=messages,
                                       json_mode=json_mode, session_id=session_id))
        if "evidencia" in data and "anclas" in messages[-1]["content"]:
            data["evidencia"] = dict.fromkeys(data["evidencia"], "cursor")
        return json.dumps(data)


def test_s3_exige_cita_minima_para_niveles_mayores_que_cero(tmp_path):
    sen = judge(_vista_cerrada(tmp_path), llm=CitaCorta(), model="falso", use_docker=False,
                use_ner=False, evidencia=True)
    assert not any(c["evidencia_verificada"] for q in sen.s3_desglose["preguntas"]
                   for c in q["criterios"].values())


def test_el_juez_no_ve_el_distrito_escrito_por_el_candidato(tmp_path):
    llm = FakeLLM()
    s = LiveSession("t-dis", llm=llm, models=MODELOS, use_docker=False, use_ner=False, runs_dir=None)
    s.start(DEMO_CV)
    pregunta = s.submit()
    while pregunta is not None:
        # En minúsculas: la lista de distritos de `sanitize` no la reconoce; la bóveda sí.
        pregunta = s.answer("Vivo en san juan de lurigancho y sigo el cursor.")
    s.close()
    al_juez = json.dumps([c["messages"] for c in llm.calls if c["role"] == "judge"], ensure_ascii=False)
    assert "lurigancho" not in al_juez.casefold()


def test_nivel_cero_no_exige_cita_minima():
    # «No sé» es toda la respuesta: corta, pero es lo único que hay que citar en un nivel 0.
    data = {"scores": {"a": 0}, "evidencia": {"a": "No sé"}}
    assert citas_no_verificadas(data, ["a"], "No sé.", minima=True) == []


def test_cita_igual_a_toda_la_respuesta_no_es_corta():
    data = {"scores": {"a": 2}, "evidencia": {"a": "Uso cursores"}}
    assert citas_no_verificadas(data, ["a"], "Uso cursores.", minima=True) == []


def test_s3_pide_cita_vacia_en_nivel_cero_y_s2_no():
    llm = FakeLLM()
    s = LiveSession("t-pide", llm=llm, models=MODELOS, use_docker=False, use_ner=False, runs_dir=None,
                    juez_evidencia=True)
    s.start(DEMO_CV)
    pregunta = s.submit()
    while pregunta is not None:
        pregunta = s.answer(RESPUESTA)
    s.close()
    sistemas = [c["messages"][0]["content"] for c in llm.calls if c["role"] == "judge"]
    s3 = [x for x in sistemas if "nivel es 0" in x]
    assert s3 and len(s3) < len(sistemas)  # solo S3 lo pide
