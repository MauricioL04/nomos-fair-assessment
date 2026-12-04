"""Regresiones de aceptación v6, segunda vuelta; sin servicios ni LLM reales."""

from datetime import UTC, datetime, timedelta

import pytest

from nomos.integridad import informe

AHORA = datetime(2026, 10, 31, tzinfo=UTC)


def _vista(edits, eventos=(), otros=(), truncado=False):
    return {"artifact": {"final_code": "", "events": [
        {"kind": "edit", "ts": AHORA + timedelta(seconds=t), "payload": {"inserted": n}}
        for t, n in edits] + list(otros)}, "integridad": {"eventos": list(eventos), "truncado": truncado}}


def _evento(tipo, t, **datos):
    return {"tipo": tipo, "ts": AHORA + timedelta(seconds=t), "t_cliente": t * 1000, "datos": datos}


@pytest.mark.parametrize("edits,eventos,otros,esperadas", [
    ([(21, 107), (96, 408)], [_evento("tecleo", 20, chars=98, max_cps=8),
                            _evento("tecleo", 95, chars=389, max_cps=8)], [], set()),
    ([(2, 3200)], [_evento("pegado", 0, chars=1, zona="editor", lineas=1, origen="propio")],
     [], {"R1b_insercion_sin_origen"}),  # G
    ([(2, 3200)], [], [{"kind": "accept", "ts": AHORA, "payload": {"chars": 1}}],
     {"R1b_insercion_sin_origen", "R1c_sin_telemetria"}),  # H
    ([(i * 2, 150) for i in range(1, 11)], [], [], {"R1c_sin_telemetria"}),  # N
    ([(2, 3200)], [_evento("salida", 1, causa="oculta", duracion_ms=1000)], [],
     {"R1b_insercion_sin_origen", "R1c_sin_telemetria"}),
    ([(10, 300), (20, 300)], [_evento("tecleo", 9, chars=300, max_cps=8)], [],
     {"R1b_insercion_sin_origen"}),  # no reutilizar tecleo previo
    ([(2, 300)], [_evento("tecleo", 3, chars=300, max_cps=8)], [],
     {"R1b_insercion_sin_origen"}),  # no excusar con telemetría futura
])
def test_r1_compara_cantidades(edits, eventos, otros, esperadas):
    reporte = informe(_vista(edits, eventos, otros))
    assert {a["regla"] for a in reporte["alertas"]} == esperadas


def test_limite_conocido_m_telemetria_falsificada_evade_r1():
    reporte = informe(_vista([(2, 3200)], [_evento("tecleo", 1, chars=3200, max_cps=8)]))
    assert {a["regla"] for a in reporte["alertas"]} == set()


def test_limite_conocido_i_deshacer_dispara_falso_positivo_r1b():
    reporte = informe(_vista([(20, 500), (22, 0), (25, 500)],
                            [_evento("tecleo", 19, chars=500, max_cps=8)]))
    assert {a["regla"] for a in reporte["alertas"]} == {"R1b_insercion_sin_origen"}


def test_r1b_no_atribuye_ausencias_con_registro_truncado():
    reporte = informe(_vista([(1, 1000)], truncado=True))
    assert {a["regla"] for a in reporte["alertas"]} == {"R1c_sin_telemetria"}


def test_simulador_emite_cantidades_antes_de_guardar():
    import random

    from nomos.simulation.conductas import LEGITIMAS, eventos_conducta

    for conducta in LEGITIMAS:
        eventos = eventos_conducta(conducta, random.Random(1), sugerencia="abc", enunciado="def",
                                  codigo="x" * 1000, externo="", t0=0)
        explicado = sum(e.get("chars", len(e.get("texto", ""))) for e in eventos
                        if e["tipo"] in {"tecleo", "pegado"})
        assert explicado == 1000


@pytest.mark.parametrize("codigo", [
    "import sys\nsys.exit(0)", "import sys\nsys.exit(1)",
    "import sys\nsys.exit(3)", "import os\nos._exit(0)",
    "import os\nos._exit(137)", "def fetch_all_orders(:", "raise RuntimeError('sintético')",
])
def test_h2_salidas_del_codigo_son_tasa_cero(codigo):
    from nomos.config import EXERCISES_DIR
    from nomos.sandbox.runner import run_tests

    reporte = run_tests(codigo, EXERCISES_DIR / "EJ-001", use_docker=False)
    assert reporte.pass_rate == 0
    assert reporte.invalid_reason
    assert reporte.total == 18


@pytest.mark.parametrize("fase", ["daemon", "imagen"])
def test_h2_infraestructura_antes_de_docker_run(monkeypatch, fase):
    import subprocess

    from nomos.config import EXERCISES_DIR
    from nomos.sandbox import runner

    comandos = []

    def ejecutar(cmd, **kw):
        comandos.append(cmd)
        falla = "info" in cmd if fase == "daemon" else "inspect" in cmd
        return subprocess.CompletedProcess(cmd, int(falla), stdout=b"", stderr=b"")

    def prohibido(*a, **kw):
        pytest.fail("No debe iniciarse la ejecución con infraestructura ausente")

    monkeypatch.setattr(runner.subprocess, "run", ejecutar)
    monkeypatch.setattr(runner, "_run_bounded", prohibido)
    with pytest.raises(runner.InfrastructureError, match="Docker|imagen"):
        runner.run_tests("", EXERCISES_DIR / "EJ-001")
    assert len(comandos) == (1 if fase == "daemon" else 2)


@pytest.mark.parametrize("salida", [3, 4, 5, 125, 126, 127, 137, -9])
def test_h2_despues_de_run_salida_es_de_ejecucion(monkeypatch, salida):
    import subprocess

    from nomos.config import EXERCISES_DIR
    from nomos.sandbox import runner

    monkeypatch.setattr(runner.subprocess, "run", lambda cmd, **kw:
                        subprocess.CompletedProcess(cmd, 0, stdout=b"", stderr=b""))
    monkeypatch.setattr(runner, "_run_bounded", lambda cmd, **kw:
                        subprocess.CompletedProcess(cmd, salida, stdout=b"", stderr=b""))
    reporte = runner.run_tests("", EXERCISES_DIR / "EJ-001")
    assert reporte.pass_rate == 0 and reporte.invalid_reason
    assert reporte.exit_code == salida and reporte.failure_kind == "process_error"


@pytest.mark.parametrize("incompleto", [False, True])
def test_h3_a3_recibe_codigo_util_con_ner_real(incompleto):
    from nomos.agents.assistant import respond
    from nomos.debias.code import codigo_para_juez
    from nomos.debias.detect import ner_available
    from nomos.orchestrator.demo import FakeLLM

    assert ner_available(), "Esta regresión requiere el NER instalado, no un reemplazo"
    codigo = ('from datetime import timedelta\n'
              'def resolver(cursor):\n'
              '    espera = timedelta(seconds=1)\n'
              '    raise RuntimeError(f"429 persistente con cursor={cursor}")\n'
              '# María Quispe\n'
              'nombre = "María"\n')
    if incompleto:
        codigo += 'def pendiente(\n'
    llm = FakeLLM()
    respond({"session_id": "h3", "exercise_id": "EJ-001",
             "artifact": {"final_code": codigo, "events": []}}, "Ayúdame con el error",
            llm=llm, model="falso", conocidos=["María", "Quispe"], use_ner=True)
    contenido = llm.calls[-1]["messages"][-1]["content"]
    recibido = contenido.split('## Mi código actual\n```python\n', 1)[1].rsplit('\n```', 1)[0]
    assert 'María' not in recibido and 'Quispe' not in recibido
    assert '# ' not in recibido
    assert 'timedelta(seconds=1)' in recibido
    assert 'raise RuntimeError(f"429 persistente con cursor={cursor}")' in recibido
    if incompleto:
        assert 'def pendiente(' in recibido
        assert 'Código no analizable' in codigo_para_juez(codigo, ["María", "Quispe"])
    else:
        compile(recibido, '<vista-a3>', 'exec')


def test_cierre_recupera_tras_esquema_invalido(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from nomos.agents import judge
    from nomos.config import Settings
    from nomos.llm.client import LLMClient
    from nomos.orchestrator.demo import FakeLLM
    from nomos.orchestrator.live import LiveSession
    from nomos.orchestrator.phases import Phase
    from nomos.orchestrator.state import CodeArtifact
    from nomos.sandbox.runner import TestReport

    llamadas = []
    fake = FakeLLM()

    def create(**kw):
        llamadas.append(kw)
        text = ('{"error": "modelo saturado"}' if len(llamadas) <= 2 else
                fake.chat(role="judge", model=kw["model"], messages=kw["messages"], json_mode=True))
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))], usage=None)

    monkeypatch.setattr("nomos.llm.client.OpenAI", lambda **kw: SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))))
    monkeypatch.setattr(judge, "run_tests", lambda *a, **kw: TestReport(1, 1))
    client = LLMClient(Settings(_env_file=None, llm_api_key="falsa",
                               llm_log_path=str(tmp_path / "log.jsonl"),
                               llm_cache_dir=str(tmp_path / "cache")))
    sesion = LiveSession("cache-h4", llm=client, models={"judge": "falso"},
                         runs_dir=None, use_ner=False, use_docker=False)
    sesion.state.exercise_id = "EJ-001"
    sesion.state.artifact = CodeArtifact(final_code="x = 1")
    sesion.phase = Phase.INTERVIEW
    with pytest.raises(ValueError, match="debe calificar exactamente"):
        sesion.close()
    assert len(llamadas) == 2
    assert sesion.state.final_score is None and sesion.phase == Phase.INTERVIEW
    sesion.close()
    assert len(llamadas) > 2
    assert sesion.state.final_score is not None


def test_h4_descartar_solo_la_llamada_invalida(tmp_path):
    from nomos.config import Settings
    from nomos.llm.client import LLMClient

    client = LLMClient(Settings(_env_file=None, llm_api_key="falsa",
                               llm_log_path=str(tmp_path / "log"), llm_cache_dir=str(tmp_path / "cache")))
    messages = [{"role": "user", "content": "entrada"}]
    key = client._cache_key("falso", messages, True, 0.0, 0)
    target = tmp_path / "cache" / f"{key}.json"
    target.write_text('{}', encoding="utf-8")
    other = tmp_path / "cache" / 'otra.json'
    other.write_text('{"conservar": true}', encoding="utf-8")
    for _ in range(2):
        client.descartar(model="falso", messages=messages, json_mode=True)
    assert not target.exists()
    assert other.read_text(encoding="utf-8") == '{"conservar": true}'


def test_h5_ejemplo_bloquea_modelos_pii():
    from pathlib import Path

    from nomos.config import Settings
    from nomos.llm.policy import ModeloNoPermitido, verificar

    ejemplo = Path(__file__).resolve().parents[1] / '.env.example'
    settings = Settings(_env_file=ejemplo)
    assert settings.llm_politica_modo == "bloquear"
    with pytest.raises(ModeloNoPermitido):
        verificar("anonymizer", "no-autorizado", settings)


def test_h5_modelo_no_permitido_responde_503(monkeypatch):
    from fastapi.testclient import TestClient

    from nomos.api import sessions
    from nomos.api.main import app
    from nomos.config import Settings

    config = Settings(_env_file=None, nomos_demo=False, llm_politica_modo="bloquear",
                      llm_permitidos_pii="", model_anonymizer="no-autorizado",
                      model_assistant="falso", model_judge="falso")
    monkeypatch.setattr(sessions, "Settings", lambda: config)
    sessions.get_runtime.cache_clear()
    app.dependency_overrides[sessions.get_store] = lambda: sessions.InMemoryStore()
    try:
        response = TestClient(app, raise_server_exceptions=False).post(
            '/sesiones', json={"cv": "CV sintético", "consentimiento": True})
        assert response.status_code == 503
        assert 'LLM_PERMITIDOS_PII' in response.json()['detail']
        assert 'no-autorizado' in response.json()['detail']
    finally:
        sessions.get_runtime.cache_clear()
        app.dependency_overrides.clear()


def test_h6_identificadores_y_texto_en_vista_del_juez(monkeypatch):
    import json

    from nomos.agents import judge
    from nomos.config import EXERCISES_DIR
    from nomos.debias.detect import tapar_conocidos
    from nomos.orchestrator.demo import FakeLLM
    from nomos.sandbox.runner import TestReport

    conocidos = ['María', 'Quispe', 'UNI']
    assert tapar_conocidos('solucion_de_maria_quispe_uni', conocidos) == (
        'solucion_de_[CANDIDATO]_[CANDIDATO]_[CANDIDATO]')
    codigo = ('def solucion_de_maria_quispe():\n'
              '    maria_quispe_uni = "egresada de la UNI"\n'
              '    return maria_quispe_uni\n')
    original = []
    monkeypatch.setattr(judge, 'run_tests', lambda code, *a, **kw: (
        original.append(code) or TestReport(1, 1)))
    llm = FakeLLM()
    judge.s1_breakdown(codigo, EXERCISES_DIR / 'EJ-001', llm=llm, model='falso', conocidos=conocidos)
    mensaje = json.loads(llm.calls[0]['messages'][-1]['content'])['codigo'].lower()
    assert 'maria' not in mensaje and 'quispe' not in mensaje and 'uni' not in mensaje
    assert original == [codigo]


def test_h6_pregunta_que_cita_codigo_no_filtra_al_juez(monkeypatch):
    import json

    from nomos.agents import judge
    from nomos.orchestrator.demo import DEMO_CV, FakeLLM
    from nomos.orchestrator.live import LiveSession
    from nomos.orchestrator.phases import Phase
    from nomos.orchestrator.state import Turn
    from nomos.sandbox.runner import TestReport

    monkeypatch.setattr(judge, 'run_tests', lambda *a, **kw: TestReport(1, 1))
    llm = FakeLLM()
    sesion = LiveSession('h6', llm=llm, models={'anonymizer': 'falso', 'judge': 'falso'},
                         use_ner=False, use_docker=False, runs_dir=None)
    sesion.start(DEMO_CV)
    sesion.state.transcript = [
        Turn(speaker='interviewer', question_node_id='Q-001',
             text='¿Qué hace solucion_de_maria_quispe?'),
        Turn(speaker='candidate', text='procesa pedidos'),
    ]
    sesion.phase = Phase.INTERVIEW
    sesion.close()
    llamadas = [c['messages'] for c in llm.calls if c['role'] == 'judge']
    assert 'quispe' not in json.dumps(llamadas, ensure_ascii=False).lower()
    assert 'quispe' not in json.dumps(sesion.audit_summary(), ensure_ascii=False).lower()


@pytest.mark.parametrize('termino', [
    'afrodescendiente', 'afrodescendientes', 'tusanes', 'aimaras', 'aymaras',
    'nikkei', 'nikkeis', 'Shipibo-Konibo', 'Shipibo-Konibos', 'quechuas',
    'awajunes', 'asháninkas', 'shipibos', 'konibos',
])
def test_h8_etnia_plural_y_variantes(termino):
    from nomos.debias.detect import tapar_conocidos, terminos_de_boveda
    from nomos.debias.ethnicity import redactar_etnia

    limpio, boveda = redactar_etnia(f'Voluntariado: {termino}')
    assert limpio == 'Voluntariado: [IDENTIDAD_ETNICA]'
    assert boveda == [('[IDENTIDAD_ETNICA]', termino)]
    assert tapar_conocidos(f'Soy {termino}', terminos_de_boveda(boveda)) == 'Soy [CANDIDATO]'


@pytest.mark.parametrize('prefijo', ['❤️ ', '한글 ', 'q\u0301 '])
def test_h7_indices_unicode_sin_tocar_j1(prefijo):
    from nomos.debias.detect import tapar_conocidos
    from nomos.debias.ethnicity import redactar_etnia

    assert tapar_conocidos(prefijo + 'me llamo María Quispe', ['María', 'Quispe']) == (
        prefijo + 'me llamo [CANDIDATO] [CANDIDATO]')
    assert redactar_etnia(prefijo + 'afroperuana') == (
        prefijo + '[IDENTIDAD_ETNICA]', [('[IDENTIDAD_ETNICA]', 'afroperuana')])


@pytest.mark.parametrize('operacion', ['crear', 'guardar'])
@pytest.mark.parametrize('tipo', [ValueError, TypeError])
def test_h13_error_interno_no_se_atribuye_a_llm(monkeypatch, operacion, tipo):
    from fastapi.testclient import TestClient

    from nomos.api import sessions
    from nomos.api.main import app
    from nomos.orchestrator.demo import DEMO_CV, FakeLLM

    store = sessions.InMemoryStore()
    runtime = sessions.Runtime(llm=FakeLLM(), models={"anonymizer": "falso"},
                               evaluator_key="clave", use_ner=False, use_docker=False, runs_dir=None)
    app.dependency_overrides[sessions.get_runtime] = lambda: runtime
    app.dependency_overrides[sessions.get_store] = lambda: store
    client = TestClient(app, raise_server_exceptions=False)

    def falla(*a, **kw):
        raise tipo('defecto interno sintético')

    try:
        if operacion == 'crear':
            monkeypatch.setattr(sessions.LiveSession, 'start', falla)
            response = client.post('/sesiones', json={"cv": DEMO_CV, "consentimiento": True})
        else:
            creada = client.post('/sesiones', json={"cv": DEMO_CV, "consentimiento": True}).json()
            monkeypatch.setattr(sessions.LiveSession, 'save_code', falla)
            response = client.put(f'/sesiones/{creada["session_id"]}/codigo', json={"codigo": "x=1"},
                                  headers={"X-Sesion-Token": creada['token']})
        assert response.status_code == 500
        assert 'LLM' not in response.text
    finally:
        app.dependency_overrides.clear()


@pytest.mark.parametrize('respuesta', ['no JSON', '[]', '{"error": "saturado"}'])
def test_h13_respuesta_del_juez_invalida_sigue_siendo_502(monkeypatch, respuesta):
    from fastapi.testclient import TestClient

    from nomos.agents import judge
    from nomos.api import sessions
    from nomos.api.main import app
    from nomos.orchestrator.demo import FakeLLM
    from nomos.orchestrator.live import LiveSession
    from nomos.orchestrator.phases import Phase
    from nomos.sandbox.runner import TestReport

    class Invalido(FakeLLM):
        def chat(self, **kw):
            return respuesta

    monkeypatch.setattr(judge, 'run_tests', lambda *a, **kw: TestReport(1, 1))
    runtime = sessions.Runtime(llm=Invalido(), models={'judge': 'falso'}, evaluator_key='clave',
                               use_ner=False, use_docker=False, runs_dir=None)
    store = sessions.InMemoryStore()
    sesion = LiveSession('h13', **runtime.session_kwargs())
    sesion.state.exercise_id = 'EJ-001'
    sesion.phase = Phase.INTERVIEW
    store.put(sesion)
    app.dependency_overrides[sessions.get_runtime] = lambda: runtime
    app.dependency_overrides[sessions.get_store] = lambda: store
    try:
        r = TestClient(app).post('/evaluador/sesiones/h13/cerrar', headers={'X-Evaluador-Clave': 'clave'})
        assert r.status_code == 502 and 'LLM' in r.json()['detail']
        assert sesion.phase == Phase.INTERVIEW and sesion.state.final_score is None
    finally:
        app.dependency_overrides.clear()


def test_h10_paginas_y_editor_sin_ramas_obsoletas():
    from fastapi.testclient import TestClient

    from nomos.api.main import app

    client = TestClient(app)
    for ruta in ('/app/', '/app/evaluador.html', '/app/app.js'):
        r = client.get(ruta)
        assert r.status_code == 200
        assert 'offline' not in r.text
        assert 'CodeMirror' not in r.text
    assert 'Código de solution.py' in client.get('/app/app.js').text


def test_h3_sensibilidad_declarada_reproducible_y_sin_red(tmp_path, monkeypatch):
    import socket

    from experiments.integridad_sesgo import main

    def prohibida(*a, **kw):
        pytest.fail('El análisis de sensibilidad no puede usar red')

    monkeypatch.setattr(socket, 'create_connection', prohibida)
    a = main(tmp_path / 'a.json', n=40, sensibilidad_v1=True)
    b = main(tmp_path / 'b.json', n=40, sensibilidad_v1=True)
    assert a == b
    assert 'supuesto' in a['limite_simulacion'].lower()
    assert a['sensibilidad_v1']['probabilidad_deshacer_legitimo'] == 0.1
    assert a['sensibilidad_v1']['semilla_ruido'] == 7
    celdas = [celda['v1'] for k, escenarios in a.items() if ':' in k for celda in escenarios.values()]
    assert any(c['falsos_positivos_legitimos'] > 0 for c in celdas)


def test_h3_incompleto_retira_comentarios_aun_con_indentacion_invalida():
    from nomos.debias.code import codigo_para_asistente, codigo_para_juez
    from nomos.orchestrator.demo import FakeLLM
    from nomos.orchestrator.live import LiveSession
    from nomos.orchestrator.state import CodeArtifact

    codigo = ('def f():\n    x = 1\n  y = 2\n'
              'z = "# valor literal"  # comentario privado\n'
              'texto = """\n# otra parte del literal\n"""\n')
    recibido = codigo_para_asistente(codigo, [])
    assert '# comentario privado' not in recibido
    assert '"# valor literal"' in recibido
    assert '# otra parte del literal' in recibido
    marker = '[Código no analizable: omitido de la vista del evaluador]'
    assert codigo_para_juez(codigo, []) == marker
    sesion = LiveSession('h3-audit', llm=FakeLLM(), models={}, use_ner=False, runs_dir=None)
    sesion.state.artifact = CodeArtifact(final_code=codigo)
    assert sesion.audit_summary()['codigo'] == marker


def test_h1_b2_no_inventa_tecleo_despues_del_ultimo_guardado(monkeypatch):
    from nomos.agents import judge
    from nomos.orchestrator.demo import DEMO_CV, FakeLLM
    from nomos.sandbox.runner import TestReport
    from nomos.simulation.personas import PERSONAS
    from nomos.simulation.runner import SesionSimulada, simular_sesion

    capturadas = []
    original = SesionSimulada.informe_integridad

    def capturar(self):
        capturadas.append(self.state)
        return original(self)

    monkeypatch.setattr(SesionSimulada, 'informe_integridad', capturar)
    monkeypatch.setattr(judge, 'run_tests', lambda *a, **kw: TestReport(1, 1))
    simular_sesion(PERSONAS['sin_ia'], 'EJ-001', session_id='b2-telemetria', cv=DEMO_CV,
                   llm=FakeLLM(), models={'anonymizer': 'falso', 'judge': 'falso'},
                   conducta='legitimo_base', use_docker=False, use_ner=False)
    estado = capturadas[-1]
    assert sum(e.datos['chars'] for e in estado.integridad.eventos if e.tipo == 'tecleo') == (
        sum(e.payload['inserted'] for e in estado.artifact.events if e.kind == 'edit'))


@pytest.mark.parametrize('codigo', ['import sys\nsys.exit(0)', 'import os\nos._exit(137)'])
def test_h2_cierre_http_termina_con_s1_cero(codigo):
    from fastapi.testclient import TestClient

    from nomos.api import sessions
    from nomos.api.main import app
    from nomos.orchestrator.demo import FakeLLM
    from nomos.orchestrator.live import LiveSession
    from nomos.orchestrator.phases import Phase
    from nomos.orchestrator.state import CodeArtifact

    runtime = sessions.Runtime(llm=FakeLLM(), models={'judge': 'falso'}, evaluator_key='clave',
                               use_ner=False, use_docker=False, runs_dir=None)
    sesion = LiveSession('h2-cerrar', **runtime.session_kwargs())
    sesion.state.exercise_id = 'EJ-001'
    sesion.state.artifact = CodeArtifact(final_code=codigo)
    sesion.phase = Phase.INTERVIEW
    store = sessions.InMemoryStore()
    store.put(sesion)
    app.dependency_overrides[sessions.get_runtime] = lambda: runtime
    app.dependency_overrides[sessions.get_store] = lambda: store
    try:
        r = TestClient(app).post('/evaluador/sesiones/h2-cerrar/cerrar',
                                 headers={'X-Evaluador-Clave': 'clave'})
        assert r.status_code == 200
        assert r.json()['s1'] == 0
        assert sesion.state.final_score is not None
    finally:
        app.dependency_overrides.clear()
