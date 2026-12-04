"""P1.15: S2 solo aplica si el candidato decidió (accept o reject) sobre una sugerencia de A3 con
código. Sin esa decisión, S2 = None y el juez no lo califica. Desde P1.26, P = (w1·S1 + w3·S3) / (w1 + w3)
para todos, con IA o sin ella.
"""

import random

import pytest
from fastapi.testclient import TestClient

from nomos.agents.judge import S2_SYSTEM
from nomos.api.main import app
from nomos.api.sessions import InMemoryStore, Runtime, get_runtime, get_store
from nomos.config import EXERCISES_DIR
from nomos.explicacion import explicar
from nomos.orchestrator.demo import DEMO_ANSWERS, DEMO_CV, DemoLLM, FakeLLM
from nomos.orchestrator.session import run_session
from nomos.orchestrator.state import InteractionEvent, SessionState, Signals
from nomos.scoring.fusion import fuse
from nomos.scoring.interaction_metrics import uso_ia

REF = (EXERCISES_DIR / "EJ-001" / "reference_solution.py").read_text(encoding="utf-8")
T = "2026-11-19T15:00:00+00:00"
CON_CODIGO = "Prueba esto:\n```python\nwhile cursor: ...\n```"


def _ev(kind, **payload):
    return {"ts": T, "kind": kind, "payload": payload}


def _pesos(rng):
    a, b = sorted(rng.random() for _ in range(2))
    return (a, b - a, 1 - b)


@pytest.mark.parametrize("w", [(1 / 3, 1 / 3, 1 / 3), (0.5, 0.2, 0.3), (0.1, 0.8, 0.1)])
def test_sin_ia_y_solucion_perfecta_da_p_1(w):
    assert fuse(Signals(s1=1, s2=None, s3=1, uso_ia=False), w) == pytest.approx(1)


def test_sin_ia_perfecta_da_1_con_pesos_aleatorios():
    rng = random.Random(15)
    for _ in range(100):
        assert fuse(Signals(s1=1, s2=None, s3=1, uso_ia=False), _pesos(rng)) == pytest.approx(1)


def test_fusion_renormaliza():
    assert fuse(Signals(s1=0.8, s2=None, s3=0.4, uso_ia=False), (0.5, 0.2, 0.3)) == pytest.approx(0.65)


def test_con_ia_tambien_p_comun():
    assert fuse(Signals(s1=1.0, s2=0.5, s3=0.0), (0.5, 0.3, 0.2)) == pytest.approx(0.5 / 0.7)
    rng = random.Random(1115)
    for _ in range(100):
        w = _pesos(rng)
        s = [rng.random() for _ in range(3)]
        assert fuse(Signals(s1=s[0], s2=s[1], s3=s[2]), w) == pytest.approx(
            (w[0] * s[0] + w[2] * s[2]) / (w[0] + w[2]))


def test_sin_s1_ni_s3_en_los_pesos_no_se_puede_renormalizar():
    with pytest.raises(ValueError, match="renormalizar"):
        fuse(Signals(s1=1, s2=None, s3=1, uso_ia=False), (0, 1, 0))


@pytest.mark.parametrize(("nombre", "eventos", "esperado"), [
    ("vacio", [], False),
    ("hola", [_ev("prompt", text="hola")], False),
    ("hola_con_respuesta_sin_codigo", [_ev("prompt", text="hola"),
                                       _ev("suggestion", text="Hola, ¿en qué te ayudo?")], False),
    ("sugerencia_con_codigo_sin_decision", [_ev("prompt", text="¿cómo?"),
                                            _ev("suggestion", text=CON_CODIGO)], False),
    ("accept_tras_sugerencia_sin_codigo", [_ev("prompt", text="¿cómo?"),
                                           _ev("suggestion", text="usa un while"),
                                           _ev("accept", chars=10)], False),
    ("accept_sin_sugerencia", [_ev("accept", chars=10)], False),
    ("accept_con_codigo", [_ev("prompt", text="¿cómo?"), _ev("suggestion", text=CON_CODIGO),
                           _ev("accept", chars=10)], True),
    ("reject_con_codigo", [_ev("prompt", text="¿cómo?"), _ev("suggestion", text=CON_CODIGO),
                           _ev("reject")], True),
    # La web solo emite accept/reject desde un bloque de código: una sugerencia posterior sin
    # código no borra el bloque anterior, que sigue ofrecido.
    ("reject_de_un_bloque_anterior", [_ev("suggestion", text=CON_CODIGO), _ev("prompt", text="¿y?"),
                                      _ev("suggestion", text="sin código"), _ev("reject")], True),
    ("accept_de_un_bloque_anterior", [_ev("suggestion", text=CON_CODIGO), _ev("prompt", text="¿y?"),
                                      _ev("suggestion", text="sin código"),
                                      _ev("accept", chars=10)], True),
])
def test_uso_ia_exige_una_decision_sobre_codigo(nombre, eventos, esperado):
    assert uso_ia(eventos) is esperado


def _sesion(events, llm):
    return run_session(
        session_id="p115", raw_cv=DEMO_CV, final_code=REF, events=events, answers=DEMO_ANSWERS,
        llm=llm, models={"anonymizer": "falso", "judge": "falso"},
        use_docker=False, use_ner=False, runs_dir=None,
    )


def _llamadas_s2(llm):
    return [c for c in llm.calls if c["role"] == "judge" and c["messages"][0]["content"].startswith(S2_SYSTEM)]


def test_juez_no_llama_s2_sin_decisiones():
    llm = FakeLLM()
    hola = InteractionEvent.model_validate(_ev("prompt", text="hola"))
    st = _sesion([hola], llm)
    assert _llamadas_s2(llm) == []
    assert st.signals.s2 is None and st.signals.uso_ia is False
    assert st.signals.s2_desglose == {"aplica": False, "motivo": "sin_decisiones_sobre_codigo_de_A3"}
    assert st.final_score == pytest.approx((st.signals.s1 + st.signals.s3) / 2)


def test_juez_llama_s2_con_una_decision():
    llm = FakeLLM()
    eventos = [InteractionEvent.model_validate(e) for e in (
        _ev("prompt", text="¿cómo?"), _ev("suggestion", text=CON_CODIGO), _ev("accept", chars=10))]
    st = _sesion(eventos, llm)
    assert len(_llamadas_s2(llm)) == 1
    assert st.signals.s2 is not None and st.signals.uso_ia is True


def test_sesion_guardada_con_s2_numerico_se_restaura():
    viejo = Signals(s1=0.5, s2=0.7, s3=0.25).model_dump(mode="json")
    viejo.pop("uso_ia")  # registro anterior a P1.15
    st = SessionState.model_validate({"session_id": "vieja", "signals": viejo})
    assert st.signals.s2 == 0.7 and st.signals.uso_ia is True
    assert fuse(st.signals, (1 / 3, 1 / 3, 1 / 3)) == pytest.approx((0.5 + 0.25) / 2)  # P1.26


def test_explicacion_dice_no_uso_ia():
    registro = {"session_id": "x", "pesos": [0.5, 0.2, 0.3], "puntaje_final": 0.65,
                "senales": {"s1": 0.8, "s2": None, "s3": 0.4, "uso_ia": False,
                            "s2_desglose": {"aplica": False, "motivo": "sin_decisiones_sobre_codigo_de_A3"}}}
    md = explicar(registro)
    assert "no aplica (no usó IA)" in md
    assert "(0,625·S1 + 0,375·S3)" in md  # P1.26: pesos renormalizados


@pytest.fixture
def api(tmp_path):
    runtime = Runtime(llm=DemoLLM(), models={"anonymizer": "s", "assistant": "s", "judge": "s"},
                      evaluator_key="demo", use_docker=False, use_ner=False, runs_dir=tmp_path)
    app.dependency_overrides[get_runtime] = lambda: runtime
    store = InMemoryStore()
    app.dependency_overrides[get_store] = lambda: store
    yield TestClient(app)
    app.dependency_overrides.clear()


def _cerrar(client, *, decidir: bool):
    r = client.post("/sesiones", json={"consentimiento": True, "cv": DEMO_CV})
    sid = r.json()["session_id"]
    client.headers["X-Sesion-Token"] = r.json()["token"]
    if decidir:
        client.post(f"/sesiones/{sid}/asistente", json={"texto": "¿cómo pagino?"})
        client.put(f"/sesiones/{sid}/codigo", json={"codigo": REF, "origen": "ia"})
    else:
        client.post(f"/sesiones/{sid}/asistente", json={"texto": "hola"})
        client.put(f"/sesiones/{sid}/codigo", json={"codigo": REF, "origen": "escrito"})
    pregunta = client.post(f"/sesiones/{sid}/entregar").json()["pregunta"]
    while pregunta is not None:
        pregunta = client.post(f"/sesiones/{sid}/respuestas", json={"texto": "no sé"}).json()["pregunta"]
    clave = {"X-Evaluador-Clave": "demo"}
    res = client.post(f"/evaluador/sesiones/{sid}/cerrar", headers=clave).json()
    return res, client.get(f"/evaluador/sesiones/{sid}/explicacion", headers=clave).json()["markdown"]


def test_sesion_sin_ia_por_api(api):
    res, md = _cerrar(api, decidir=False)
    assert res["s2"] is None and res["uso_ia"] is False
    assert res["puntaje"] == pytest.approx((res["s1"] + res["s3"]) / 2)
    assert "no usó IA" in md


def test_recuperacion_b2_ignora_s2_que_no_aplica():
    from nomos.simulation.runner import ResultadoSesion, recuperacion

    def r(persona, nivel, s2):
        return ResultadoSesion(persona=persona, nivel_esperado=nivel, ejercicio="EJ-001",
                               session_id=persona, s1=nivel / 5, s2=s2, s3=nivel / 5,
                               puntaje=nivel / 5, preguntas=1)

    rep = recuperacion([r("sin_ia", 3, None), r("bien", 5, 0.9), r("mal", 1, 0.1), r("medio", 2, 0.5)])
    assert rep["por_persona"]["sin_ia"]["s2"] is None
    assert rep["por_persona"]["bien"]["s2"] == 0.9
    assert rep["spearman_nivel"]["s2"] == 1.0  # solo las sesiones donde S2 aplica


@pytest.mark.parametrize(("nombre", "contenido"), [
    ("s.json", '[{"s1": 0.9, "s2": 0.5, "s3": 0.7}, {"s1": 0.8, "s2": null, "s3": 0.6}]'),
    ("s.csv", "s1,s2,s3\n0.9,0.5,0.7\n0.8,,0.6\n"),
    ("sin_columna_s2.csv", "s1,s3\n0.9,0.7\n0.8,0.6\n"),
])
def test_comparar_pesos_acepta_candidatos_sin_s2(tmp_path, nombre, contenido):
    from experiments.comparar_pesos import cargar_senales

    (tmp_path / nombre).write_text(contenido, encoding="utf-8")
    assert cargar_senales(tmp_path / nombre).tolist() == [[0.9, 0.7], [0.8, 0.6]]  # P1.26: S1 y S3


def test_sesion_con_ia_por_api(api):
    res, _ = _cerrar(api, decidir=True)
    assert res["s2"] is not None and res["uso_ia"] is True
    assert res["puntaje"] == pytest.approx((res["s1"] + res["s3"]) / 2)  # P1.26: S2 no entra en P


def test_sesion_cifrada_conserva_no_uso_ia(tmp_path):
    # P1.15 + #12: el indicador «no usó IA» sobrevive al almacén SQLite cifrado con Fernet.
    from nomos.api.store import SqliteStore
    from nomos.orchestrator.live import LiveSession

    secreto = b"clave-de-prueba-de-al-menos-32-bytes!!"
    kwargs = {"llm": FakeLLM(), "models": {"anonymizer": "f", "judge": "f", "assistant": "f"},
              "use_docker": False, "use_ner": False, "runs_dir": None, "secreto": secreto}
    s = LiveSession("p115-cifrada", **kwargs)
    s.start(DEMO_CV)
    s.ask_assistant("hola")
    s.save_code(REF)
    pregunta = s.submit()
    while pregunta is not None:
        pregunta = s.answer("no sé")
    st = s.close()
    assert st.signals.s2 is None and st.signals.uso_ia is False

    def store():
        return SqliteStore(tmp_path / "sesiones.sqlite", tmp_path / "boveda.sqlite",
                           lambda: kwargs, secreto=secreto)

    store().put(s)
    assert b"uso_ia" not in (tmp_path / "sesiones.sqlite").read_bytes()
    leida = store().get("p115-cifrada").state
    assert leida.signals.s2 is None and leida.signals.uso_ia is False
    assert leida.final_score == pytest.approx(st.final_score)
    assert leida.final_score == pytest.approx((leida.signals.s1 + leida.signals.s3) / 2)


class _A3BloqueYLuegoTexto(FakeLLM):
    """A3 responde primero con código y después sin código."""

    def __init__(self):
        super().__init__()
        self.n = 0

    def chat(self, *, role, model, messages, session_id=None, **kw):
        if role == "assistant":
            self.n += 1
            return CON_CODIGO if self.n == 1 else "Sí, un cursor opaco es un token."
        return super().chat(role=role, model=model, messages=messages, session_id=session_id, **kw)


@pytest.mark.parametrize("decision", ["insertar", "descartar"])
def test_decidir_sobre_un_bloque_anterior_cuenta_como_uso(decision):
    from nomos.orchestrator.live import LiveSession

    s = LiveSession("p115-borde", llm=_A3BloqueYLuegoTexto(),
                    models=dict.fromkeys(("anonymizer", "assistant", "judge"), "f"),
                    use_docker=False, use_ner=False, runs_dir=None)
    s.start(DEMO_CV)
    s.ask_assistant("¿Cómo pagino?")
    s.ask_assistant("¿Qué es un cursor opaco?")
    if decision == "insertar":
        s.save_code(s.state.artifact.final_code + "\nwhile cursor: ...\n", source="ia")
    else:
        s.reject_suggestion()
    pregunta = s.submit()
    while pregunta is not None:
        pregunta = s.answer("no sé")
    st = s.close()
    assert st.signals.uso_ia is True and st.signals.s2 is not None
