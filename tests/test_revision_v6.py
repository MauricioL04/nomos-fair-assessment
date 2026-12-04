import json
import subprocess
from types import SimpleNamespace

import pytest

from nomos.agents import judge
from nomos.config import EXERCISES_DIR
from nomos.orchestrator.demo import DEMO_CV, FakeLLM
from nomos.orchestrator.live import LiveSession
from nomos.sandbox.runner import TestReport


@pytest.mark.parametrize("code", [
    '# Autora: María Quispe, egresada de la UNI\n"""María Quispe"""\nx = "María"\n',
    'x = f"María Quispe {1 + 1}"\n',
    'x = "Mar\\u00eda"\n',
])
def test_juez_no_recibe_identidad_en_el_codigo(monkeypatch, code):
    originals = []
    monkeypatch.setattr(judge, "run_tests", lambda c, *a, **kw: (
        originals.append(c) or TestReport(1, 1)
    ))
    llm = FakeLLM()
    session = LiveSession("v6", llm=llm, models={"anonymizer": "falso", "judge": "falso"},
                          use_docker=False, use_ner=False, runs_dir=None)
    session.start(DEMO_CV)
    session.save_code(code)
    q = session.submit()
    while q is not None:
        q = session.answer("No sé")
    session.close()
    quality = next(c for c in llm.calls if c["role"] == "judge")
    text = json.dumps(quality["messages"], ensure_ascii=False)
    assert "María" not in text and "Quispe" not in text and "egresada" not in text
    assert "Mar\\u00eda" not in json.loads(quality["messages"][-1]["content"])["codigo"]
    assert originals == [code]
    assert session.state.artifact.final_code == code


def test_auditoria_limpia_codigo_y_eventos():
    session = LiveSession("v6", llm=FakeLLM(), models={"anonymizer": "falso"},
                          use_docker=False, use_ner=False, runs_dir=None)
    session.start(DEMO_CV)
    session.save_code('# María Quispe\nx = "María"')
    session._log("prompt", text="Hola, soy María Quispe de la Universidad Nacional de Ingeniería")
    audit = session.audit_summary()
    assert "María" not in audit["codigo"]
    assert "Quispe" not in json.dumps(audit["eventos"], ensure_ascii=False)


def test_docker_caido_es_infraestructura(monkeypatch):
    from nomos.sandbox import runner

    monkeypatch.setattr(runner.subprocess, "run", lambda cmd, **kw:
                        subprocess.CompletedProcess(cmd, 1, stdout=b"", stderr=b""))
    with pytest.raises(RuntimeError, match="Docker"):
        runner.run_tests("", EXERCISES_DIR / "EJ-001")


def test_cierre_infraestructura_devuelve_503_y_sigue_abierto(monkeypatch):
    from fastapi.testclient import TestClient

    from nomos.api.main import app
    from nomos.api.sessions import InMemoryStore, Runtime, get_runtime, get_store
    from nomos.orchestrator.phases import Phase
    from nomos.orchestrator.state import CodeArtifact

    store = InMemoryStore()
    runtime = Runtime(llm=FakeLLM(), models={"judge": "falso"}, evaluator_key="test",
                      use_docker=True, use_ner=False, runs_dir=None)
    session = LiveSession("infra", **runtime.session_kwargs())
    session.state.exercise_id = "EJ-001"
    session.state.artifact = CodeArtifact(final_code="")
    session.phase = Phase.INTERVIEW
    store.put(session)
    monkeypatch.setattr("nomos.sandbox.runner.subprocess.run", lambda cmd, **kw:
                        subprocess.CompletedProcess(cmd, 1, stdout=b"", stderr=b""))
    app.dependency_overrides[get_runtime] = lambda: runtime
    app.dependency_overrides[get_store] = lambda: store
    try:
        response = TestClient(app).post("/evaluador/sesiones/infra/cerrar",
                                       headers={"X-Evaluador-Clave": "test"})
        assert response.status_code == 503
        assert session.phase == Phase.INTERVIEW
        assert session.state.final_score is None
    finally:
        app.dependency_overrides.clear()


@pytest.mark.parametrize("bad", ["", "no es JSON"])
def test_no_se_cachea_respuesta_vacia_o_json_invalido(tmp_path, monkeypatch, bad):
    from nomos.config import Settings
    from nomos.llm.client import LLMClient

    contents = iter([bad, '{"scores": {}}'])
    def create(**kw):
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=next(contents)))],
                               usage=None, model="efectivo", provider="proveedor")
    monkeypatch.setattr("nomos.llm.client.OpenAI", lambda **kw: SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))))
    client = LLMClient(Settings(_env_file=None, llm_api_key="falsa",
                               llm_log_path=str(tmp_path / "log.jsonl"),
                               llm_cache_dir=str(tmp_path / "cache")))
    kwargs = {"role": "judge", "model": "falso", "messages": [{"role": "user", "content": "hola"}],
              "json_mode": True}
    assert client.chat(**kwargs) == bad
    assert client.chat(**kwargs) == '{"scores": {}}'
    log = [json.loads(line) for line in (tmp_path / "log.jsonl").read_text().splitlines()]
    assert log[-1]["response_model"] == "efectivo"
    assert log[-1]["response_provider"] == "proveedor"
    assert client.chat(**kwargs) == '{"scores": {}}'
    cached = json.loads((tmp_path / "log.jsonl").read_text().splitlines()[-1])
    assert cached["cached"] is True and cached["response_provider"] == "proveedor"


def test_cierre_recupera_tras_json_invalido(monkeypatch):
    monkeypatch.setattr(judge, "run_tests", lambda *a, **kw: TestReport(1, 1))
    class InvalidoUnaVez(FakeLLM):
        intentos = 0
        def chat(self, **kw):
            if kw["role"] == "judge":
                self.intentos += 1
                if self.intentos == 1:
                    return ""
            return super().chat(**kw)
    llm = InvalidoUnaVez()
    result = judge.s1_breakdown("x = 1", EXERCISES_DIR / "EJ-001", llm=llm, model="falso")
    assert result["s1"] > 0
    assert llm.intentos == 2


def test_a3_limpia_mensajes_efectivos_y_conserva_prompt():
    llm = FakeLLM()
    session = LiveSession("a3", llm=llm,
                          models={"anonymizer": "falso", "assistant": "falso"},
                          use_ner=False, use_docker=False, runs_dir=None)
    session.start(DEMO_CV)
    session.save_code('# María Quispe\nx = "María"')
    prompt = "Hola, soy María Quispe, egresada de la Universidad Nacional de Ingeniería"
    session.ask_assistant(prompt)
    session.ask_assistant("Revisa lo anterior")
    for call in (c for c in llm.calls if c["role"] == "assistant"):
        text = json.dumps(call["messages"][1:], ensure_ascii=False)
        assert "María" not in text and "Quispe" not in text and "egresada" not in text
    assert session.state.artifact.events[-4].payload["text"] == prompt


def test_a4_limpia_respuesta_antes_de_llm():
    from nomos.agents.interviewer import nivel_respuesta

    class Captura:
        def chat(self, **kw):
            self.messages = kw["messages"]
            return '{"nivel": 2}'
    llm = Captura()
    nivel_respuesta("Q-001", "Soy María Quispe, egresada de la UNI", llm=llm, model="falso",
                    conocidos=["María", "Quispe", "UNI"], use_ner=False)
    assert "María" not in str(llm.messages) and "egresada" not in str(llm.messages)


def test_consentimiento_se_exige_en_api():
    from pydantic import ValidationError

    from nomos.api.sessions import NuevaSesion

    with pytest.raises(ValidationError):
        NuevaSesion(cv=DEMO_CV)
    with pytest.raises(ValidationError):
        NuevaSesion(cv=DEMO_CV, consentimiento=False)


def test_conocidos_sin_tildes_y_correo_completo():
    from nomos.debias.detect import tapar_conocidos

    assert tapar_conocidos("Me llamo Maria; maria.quispe@example.com", ["María", "Quispe"]) == (
        "Me llamo [CANDIDATO]; [CORREO]")


def test_lexicon_etnico_preserva_voluntariado_y_b1():
    from nomos.debias.ethnicity import redactar_etnia

    text, removed = redactar_etnia("Voluntariado: Asociación de Jóvenes Afroperuanos")
    assert text == "Voluntariado: Asociación de Jóvenes [IDENTIDAD_ETNICA]"
    assert removed
    for dataset in ("B1/b1.jsonl", "B1p/b1p.jsonl", "B1pp/b1pp.jsonl"):
        for line in (EXERCISES_DIR.parent / "datasets" / dataset).read_text(encoding="utf-8").splitlines():
            original = json.loads(line)["texto"]
            assert redactar_etnia(original) == (original, [])


def test_ner_requerido_falla_cerrado(monkeypatch):
    from nomos.debias import pipeline

    monkeypatch.setattr(pipeline, "ner_available", lambda: False)
    with pytest.raises(RuntimeError, match="NER"):
        from nomos.debias.determinista import llm_determinista

        pipeline.desesgar("Trabajé con Ana Chong", llm_determinista, use_ner=True)


def test_integridad_detecta_edit_masivo_sin_pegado_y_sin_telemetria():
    from nomos.integridad import informe

    vista = {"exercise_id": "EJ-001", "artifact": {
        "final_code": "# ejemplo\n" * 100,
        "events": [{"kind": "edit", "ts": "2026-10-31T00:00:00+00:00",
                    "payload": {"inserted": 1000}}]}, "transcript": [], "integridad": {}}
    reglas = {a["regla"] for a in informe(vista)["alertas"]}
    assert {"R1b_insercion_sin_origen", "R1c_sin_telemetria"} <= reglas


def test_r5_construcciones_sin_identificadores_solo_informa():
    from nomos.integridad import informe

    code = "def procesar_pedidos(cliente):\n    for pedido in cliente:\n        print(pedido)\n"
    vista = {"exercise_id": "EJ-001", "artifact": {"final_code": code, "events": []},
             "integridad": {}, "transcript": [
                 {"speaker": "interviewer", "question_node_id": "integridad:procesar_pedidos:1"},
                 {"speaker": "candidate", "text": "Esta función recorre los datos, valida errores y devuelve el resultado."}]}
    reporte = informe(vista)
    assert not reporte["alertas"]
    assert reporte["contexto"]["explicaciones_sin_identificadores"] == 1


def test_demo_distingue_referencia_de_no_se():
    from nomos.agents.judge import score_s2, score_s3
    from nomos.orchestrator.demo import DemoLLM, demo_events

    llm = DemoLLM()
    def s3(answer):
        return score_s3([
            {"speaker": "interviewer", "text": "¿Cómo reintentas?", "question_node_id": "Q-002"},
            {"speaker": "candidate", "text": answer}],
            llm=llm, model="simulado", session_id="demo", use_ner=False)
    assert s3("Uso Retry-After para reintentar la página con el cursor") > s3("No sé")
    assert score_s2([e.model_dump(mode="json") for e in demo_events()], llm=llm,
                    model="simulado", session_id="demo", use_ner=False) > score_s2(
                        [], llm=llm, model="simulado", session_id="demo", use_ner=False)


def test_pagina_evaluador_existe_y_pide_clave():
    from fastapi.testclient import TestClient

    from nomos.api.main import app

    response = TestClient(app).get("/app/evaluador.html")
    assert response.status_code == 200
    assert "simulado" in response.text.lower()
    assert 'type="password"' in response.text


def test_api_limita_cuerpos_grandes():
    from pydantic import ValidationError

    from nomos.api.sessions import Codigo, Mensaje, NuevaSesion

    for model, kwargs in [(Codigo, {"codigo": "x" * 50_001}),
                          (Mensaje, {"texto": "x" * 10_001}),
                          (NuevaSesion, {"cv": "x" * 50_001, "consentimiento": True})]:
        with pytest.raises(ValidationError):
            model(**kwargs)


def test_diff_grande_alinea_lineas_sin_inflar_el_interior():
    from nomos.orchestrator.live import _diff_sizes

    old = "inicio = 1\n" + "conservar = True\n" * 400 + "fin = 1\n"
    new = old.replace("inicio = 1", "inicio = 2").replace("fin = 1", "fin = 2")
    assert _diff_sizes(old, new) == (len("inicio = 2\nfin = 2\n"), len("inicio = 1\nfin = 1\n"))
    assert _diff_sizes("a" * 20_000, "b" * 20_000) == (20_000, 20_000)


def test_docker_limpia_contenedor_y_restringe_privilegios(monkeypatch):
    from nomos.sandbox import runner

    calls = []
    def run(cmd, **kw):
        calls.append(cmd)
        if "run" in cmd:
            raise subprocess.TimeoutExpired(cmd, 1)
        return subprocess.CompletedProcess(cmd, 0, stdout=b"", stderr=b"")
    monkeypatch.setattr(runner.subprocess, "run", run)
    # El transporte acotado se reemplaza solo en esta prueba de comandos Docker.
    if hasattr(runner, "_run_bounded"):
        monkeypatch.setattr(runner, "_run_bounded", run)
    report = runner.run_tests("", EXERCISES_DIR / "EJ-001")
    assert report.timed_out
    command = next(c for c in calls if "run" in c)
    assert "--cap-drop=ALL" in command
    assert "--security-opt=no-new-privileges" in command
    name = command[command.index("--name") + 1]
    assert ["docker", "rm", "-f", name] in calls


def test_sandbox_acota_salida_real_local():
    import sys

    from nomos.sandbox.runner import OutputLimitError, _run_bounded, run_tests

    # M4: la salida de la solución ya no llega al veredicto (va a otro proceso y se descarta);
    # su fallo cuenta como fallo de la solución, no como salida excesiva.
    reference = (EXERCISES_DIR / "EJ-001/reference_solution.py").read_text(encoding="utf-8")
    report = run_tests(reference + '\nprint("x" * 2_000_000)\nraise RuntimeError("salida sintética")\n', EXERCISES_DIR / "EJ-001",
                       use_docker=False)
    assert report.failure_kind == "collection_error"
    assert report.pass_rate == 0
    # El tope de 1 MiB sigue sobre la salida de pytest, de donde sale el veredicto.
    ruidoso = [sys.executable, "-c", "import sys; sys.stderr.write('x' * 2_000_000)"]
    with pytest.raises(OutputLimitError):
        _run_bounded(ruidoso, cwd=None, timeout=30, peer=([sys.executable, "-c", "pass"], None))


def test_cierre_no_sobrescribe_parcial(tmp_path):
    from experiments.cierre_s1_analisis import guardar_analisis

    target = tmp_path / "analisis.json"
    target.write_text('{"historico": true}\n', encoding="utf-8")
    before = target.read_bytes()
    report = {"status": "parcial", "missing_models": ["pendiente"], "models": {}}
    assert guardar_analisis(tmp_path, report) is False
    assert target.read_bytes() == before
    assert json.loads((tmp_path / "analisis_parcial.json").read_text(encoding="utf-8")) == report
