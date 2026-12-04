"""Telemetría por HTTP: minimización, fronteras e invariancia del juez."""

import json
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from nomos.api.main import app
from nomos.api.sessions import InMemoryStore, Runtime, get_runtime, get_store
from nomos.config import EXERCISES_DIR
from nomos.integridad import CONSENTIMIENTO_CAMARA_VERSION
from nomos.orchestrator.demo import DEMO_CV, FakeLLM

CLAVE = {"X-Evaluador-Clave": "clave"}
AHORA = datetime(2026, 10, 27, tzinfo=UTC)
EXTERNO = "SECRETO_" + "x\n" * 10


@pytest.fixture
def entorno(tmp_path):
    store = InMemoryStore()
    runtime = Runtime(llm=FakeLLM(), models=dict.fromkeys(("anonymizer", "assistant", "judge"), "falso"),
                      evaluator_key="clave", use_docker=False, use_ner=False, runs_dir=tmp_path,
                      clock=lambda: AHORA)
    app.dependency_overrides[get_runtime] = lambda: runtime
    app.dependency_overrides[get_store] = lambda: store
    yield TestClient(app), store, runtime
    app.dependency_overrides.clear()


def _crear(client):
    r = client.post("/sesiones", json={"consentimiento": True, "cv": DEMO_CV})
    assert r.status_code == 201
    client.headers["X-Sesion-Token"] = r.json()["token"]
    return r.json()["session_id"]


def _enviar(client, sid, eventos):
    return client.post(f"/sesiones/{sid}/integridad", json={"eventos": eventos})


def _pegado(texto=EXTERNO):
    return {"tipo": "pegado", "t": 1, "zona": "editor", "texto": texto}


def test_telemetria_fuera_del_log_sin_texto_y_persistida(entorno):
    client, store, runtime = entorno
    sid = _crear(client)
    assert _enviar(client, sid, [_pegado()]).status_code == 204
    sesion = store.get(sid)
    assert sesion.state.integridad.eventos[0].datos["origen"] == "externo"
    assert all(e.kind != "pegado" for e in sesion.state.artifact.events)
    snap, vault = sesion.snapshot()
    assert "SECRETO_" not in json.dumps(snap)
    restaurada = type(sesion).restore(snap, vault, **runtime.session_kwargs())
    assert restaurada.informe_integridad() == sesion.informe_integridad()
    assert "integridad" not in client.get(f"/sesiones/{sid}/estado").text
    informe = client.get(f"/evaluador/sesiones/{sid}", headers=CLAVE).json()["integridad"]
    assert informe["revision_humana"]


def test_el_pegado_se_clasifica_con_el_codigo_previo(entorno):
    client, store, _ = entorno
    sid = _crear(client)
    assert _enviar(client, sid, [_pegado()]).status_code == 204
    client.put(f"/sesiones/{sid}/codigo", json={"codigo": EXTERNO})
    assert _enviar(client, sid, [_pegado()]).status_code == 204
    assert [e.datos["origen"] for e in store.get(sid).state.integridad.eventos] == ["externo", "propio"]


@pytest.mark.parametrize("eventos", [
    [_pegado()] * 101, [_pegado("a" * 50001)], [{"tipo": "teclas", "t": 1}],
    [{"tipo": "pegado", "t": 1, "texto": "x"}], [{"tipo": "pegado", "t": 1, "zona": "enunciado", "texto": "x"}],
    [{"tipo": "copia", "t": 1, "zona": "chat", "chars": -1}],
    [{"tipo": "tecleo", "t": 1, "chars": 1, "max_cps": float("inf")}],
    [{"tipo": "tecleo", "t": 1, "chars": 1}], [{"tipo": "salida", "t": 1, "causa": "oculta"}],
    [{"tipo": "salida", "t": 1, "causa": "oculta", "duracion_ms": 86400001}],
    [{"tipo": "pantalla_completa", "t": 1}],
])
def test_limites_del_lote_no_mutan_la_sesion(entorno, eventos):
    client, store, _ = entorno
    sid = _crear(client)
    # JSON no permite infinito; se usa su representación textual para probar la frontera.
    body = json.dumps({"eventos": eventos}).replace("Infinity", "1e999")
    assert client.post(f"/sesiones/{sid}/integridad", content=body,
                       headers={"Content-Type": "application/json"}).status_code == 422
    assert store.get(sid).state.integridad.eventos == []


def test_tope_por_sesion(entorno):
    client, store, _ = entorno
    sid = _crear(client)
    lote = [{"tipo": "copia", "t": 1, "zona": "editor", "chars": 1}] * 100
    for _ in range(51):
        assert _enviar(client, sid, lote).status_code == 204
    registro = store.get(sid).state.integridad
    assert len(registro.eventos) == 5000 and registro.truncado


def test_token_y_fase(entorno):
    client, store, _ = entorno
    sid = _crear(client)
    token = client.headers.pop("X-Sesion-Token")
    assert _enviar(client, sid, [_pegado()]).status_code == 403
    client.headers["X-Sesion-Token"] = token
    pregunta = client.post(f"/sesiones/{sid}/entregar").json()["pregunta"]
    assert _enviar(client, sid, [_pegado()]).status_code == 204  # entrevista permitida
    while pregunta is not None:
        pregunta = client.post(f"/sesiones/{sid}/respuestas", json={"texto": "cursor"}).json()["pregunta"]
    assert _enviar(client, sid, [_pegado()]).status_code == 409
    assert len(store.get(sid).state.integridad.eventos) == 1


def test_invariancia_del_puntaje_y_llamadas_y_registro(entorno, tmp_path):
    client, _, runtime = entorno
    resultados, llamadas, informes = [], [], []
    codigo = (EXERCISES_DIR / "EJ-001/reference_solution.py").read_text(encoding="utf-8")
    for con_telemetria in (False, True):
        runtime.llm = FakeLLM()
        sid = _crear(client)
        if con_telemetria:
            eventos = [{"tipo": "salida", "t": 1, "causa": "oculta", "duracion_ms": 60000},
                       {**_pegado("externo\n" * 20), "t": 2},
                       {"tipo": "tecleo", "t": 3, "chars": 30, "max_cps": 30}]
            assert _enviar(client, sid, eventos).status_code == 204
        else:
            assert _enviar(client, sid, [{"tipo": "tecleo", "t": 1,
                                         "chars": len(codigo), "max_cps": 8}]).status_code == 204
        client.put(f"/sesiones/{sid}/codigo", json={"codigo": codigo})
        pregunta = client.post(f"/sesiones/{sid}/entregar").json()["pregunta"]
        while pregunta is not None:
            pregunta = client.post(f"/sesiones/{sid}/respuestas", json={
                "texto": "Uso el cursor y manejo excepciones al recorrer cada página con cuidado.",
            }).json()["pregunta"]
        r = client.post(f"/evaluador/sesiones/{sid}/cerrar", headers=CLAVE)
        assert r.status_code == 200
        resultados.append({k: r.json()[k] for k in ("s1", "s2", "s3", "puntaje")})
        llamadas.append([c["messages"] for c in runtime.llm.calls if c["role"] == "judge"])
        informes.append(client.get(f"/evaluador/sesiones/{sid}", headers=CLAVE).json()["integridad"])
        registro = json.loads((tmp_path / "sessions" / f"{sid}.json").read_text(encoding="utf-8"))
        assert registro["integridad"] == informes[-1]
    assert resultados[0] == resultados[1] and llamadas[0] == llamadas[1]
    assert not informes[0]["revision_humana"] and informes[1]["revision_humana"]
    assert {a["regla"] for a in informes[1]["alertas"]} >= {"R1_pegado_externo", "R3_salida_y_pegado", "R4_rafaga"}
    resumen = client.get("/evaluador/sesiones", headers=CLAVE).json()
    assert [s["revision_humana"] for s in resumen] == [False, True]
    # E1/E2: el motivo, legible y con su regla, ya viene en la lista.
    assert resumen[0]["motivos_revision"] == []
    assert "Pegado externo de 160 caracteres (20 líneas) en el editor (R1)" in resumen[1]["motivos_revision"]
    assert {m.rsplit("(", 1)[1] for m in resumen[1]["motivos_revision"]} >= {"R1)", "R3)", "R4)"}
    assert "alerta" not in client.get(f"/sesiones/{sid}/estado").text


# --- Cámara opcional (C1 y C3, §2.11) --------------------------------------------------------

VERSION_CAMARA = CONSENTIMIENTO_CAMARA_VERSION


def _camara(client, sid, aceptado=True, version=VERSION_CAMARA, nivel=None):
    cuerpo = {"aceptado": aceptado, "version": version}
    if nivel is not None:
        cuerpo["nivel"] = nivel
    return client.post(f"/sesiones/{sid}/camara", json=cuerpo)


def _ausente(duracion_ms=10_000, t=5):
    return {"tipo": "rostro_ausente", "t": t, "duracion_ms": duracion_ms}


def test_con_la_bandera_se_ofrece_la_camara(entorno):
    client, _, runtime = entorno
    r = client.post("/sesiones", json={"consentimiento": True, "cv": DEMO_CV})
    assert r.json()["camara_ofrecida"] is False
    client.headers["X-Sesion-Token"] = r.json()["token"]
    assert _camara(client, r.json()["session_id"]).status_code == 409  # sin la bandera
    runtime.camara = True
    assert client.post("/sesiones", json={"consentimiento": True, "cv": DEMO_CV}).json()["camara_ofrecida"]


@pytest.mark.parametrize("evento", [
    {**_ausente(), "imagen": "data:image/png;base64,AAAA"},
    {"tipo": "mas_de_un_rostro", "t": 1, "duracion_ms": 3000, "cajas": [[0, 0, 1, 1]]},
    {"tipo": "camara", "t": 1, "estado": "activada", "puntaje": 0.9},
    {"tipo": "tecleo", "t": 1, "chars": 1, "max_cps": 1, "teclas": "abc"},
])
def test_evento_con_campo_extra_da_422(entorno, evento):
    client, store, runtime = entorno
    runtime.camara = True
    sid = _crear(client)
    assert _camara(client, sid).status_code == 204
    assert _enviar(client, sid, [evento]).status_code == 422
    assert client.post(f"/sesiones/{sid}/integridad", json={"eventos": [], "extra": 1}).status_code == 422
    assert store.get(sid).state.integridad.eventos == []


@pytest.mark.parametrize("evento", [
    {"tipo": "rostro_ausente", "t": 1},
    {"tipo": "camara", "t": 1, "estado": "salida"},
    {"tipo": "pantalla_completa", "t": 1, "estado": "apagada"},
    _ausente(duracion_ms=-1),
    _ausente(duracion_ms=60_001 + 1),  # más que la sesión abierta (reloj fijo) + 1 min de holgura
    _ausente(t=-1),
    {"tipo": "mirada_fuera", "t": 1},
    {"tipo": "mirada_fuera", "t": 1, "duracion_ms": -1},
    {"tipo": "mirada_fuera", "t": 1, "duracion_ms": 60_001 + 1},
])
def test_duracion_fuera_de_rango_da_422(entorno, evento):
    client, store, runtime = entorno
    runtime.camara = True
    sid = _crear(client)
    assert _camara(client, sid).status_code == 204
    assert _enviar(client, sid, [evento]).status_code == 422
    assert store.get(sid).state.integridad.eventos == []


def test_consentimiento_camara_guarda_version_y_fecha(entorno):
    client, store, runtime = entorno
    runtime.camara = True
    sid = _crear(client)
    assert _camara(client, sid, version="camara-otra").status_code == 422
    assert client.post(f"/sesiones/{sid}/camara", json={"aceptado": True, "version": VERSION_CAMARA,
                                                         "extra": 1}).status_code == 422
    assert "camara" not in store.get(sid).state.consentimiento
    assert _camara(client, sid).status_code == 204
    consentimiento = store.get(sid).state.consentimiento
    assert consentimiento["camara"] == {"version": VERSION_CAMARA, "fecha": AHORA.isoformat(), "aceptado": True,
                                        "nivel": "rostros"}
    assert consentimiento["version"] == "2026-10-31.1"  # el general sigue intacto
    # El evaluador no ve si hubo cámara ni su nivel: solo sus alertas.
    vista = client.get(f"/evaluador/sesiones/{sid}", headers=CLAVE).json()
    assert "camara" not in vista["consentimiento"] and "nivel" not in json.dumps(vista["consentimiento"])
    token = client.headers.pop("X-Sesion-Token")
    assert _camara(client, sid).status_code == 403
    client.headers["X-Sesion-Token"] = token


def test_consentimiento_guarda_nivel(entorno):
    client, store, runtime = entorno
    runtime.camara = True
    sid = _crear(client)
    assert _camara(client, sid, nivel="todo").status_code == 422
    assert "camara" not in store.get(sid).state.consentimiento
    assert _camara(client, sid, nivel="orientacion").status_code == 204
    assert store.get(sid).state.consentimiento["camara"]["nivel"] == "orientacion"


def _tecleo(t=1):
    return {"tipo": "tecleo", "t": t, "chars": 5, "max_cps": 2}


def _orientacion(tipo="cabeza_girada", duracion_ms=12_000, t=6):
    return {"tipo": tipo, "t": t, "duracion_ms": duracion_ms}


def test_orientacion_sin_nivel_se_descarta(entorno):
    client, store, runtime = entorno
    runtime.camara = True
    lote = [_tecleo(), _orientacion(), {"tipo": "mas_de_un_rostro", "t": 9, "duracion_ms": 4000}]
    sid = _crear(client)
    assert _camara(client, sid).status_code == 204  # sin nivel: rostros
    assert _enviar(client, sid, lote).status_code == 204
    registro = store.get(sid).state.integridad
    assert [e.tipo for e in registro.eventos] == ["tecleo", "mas_de_un_rostro"]
    assert registro.camara_descartados == 1
    sid = _crear(client)
    assert _camara(client, sid, nivel="orientacion").status_code == 204
    assert _enviar(client, sid, lote).status_code == 204
    registro = store.get(sid).state.integridad
    assert [e.tipo for e in registro.eventos] == ["tecleo", "cabeza_girada", "mas_de_un_rostro"]
    assert registro.camara_descartados == 0


def test_consentimiento_de_otra_version_no_vale(entorno):
    client, store, runtime = entorno
    runtime.camara = True
    sid = _crear(client)
    # Una sesión restaurada con el consentimiento de una versión anterior del texto.
    store.get(sid).state.consentimiento["camara"] = {
        "version": "camara-1999-01-01.1", "fecha": AHORA.isoformat(), "aceptado": True, "nivel": "orientacion"}
    assert _enviar(client, sid, [_ausente(), _tecleo()]).status_code == 204
    registro = store.get(sid).state.integridad
    assert [e.tipo for e in registro.eventos] == ["tecleo"] and registro.camara_descartados == 1


def test_evento_orientacion_con_angulo_da_422(entorno):
    client, store, runtime = entorno
    runtime.camara = True
    sid = _crear(client)
    assert _camara(client, sid, nivel="orientacion").status_code == 204
    evento = {"tipo": "cabeza_girada", "t": 1, "duracion_ms": 2000, "yaw": 35}
    assert _enviar(client, sid, [evento]).status_code == 422
    assert store.get(sid).state.integridad.eventos == []


def test_eventos_de_camara_sin_consentimiento_se_descartan(entorno):
    client, store, runtime = entorno
    runtime.camara = True
    sid = _crear(client)
    tecleo = {"tipo": "tecleo", "t": 1, "chars": 5, "max_cps": 2}
    assert _enviar(client, sid, [tecleo, _ausente()]).status_code == 204
    registro = store.get(sid).state.integridad
    assert [e.tipo for e in registro.eventos] == ["tecleo"] and registro.camara_descartados == 1
    # Después de revocar, igual: se descarta solo el evento de cámara.
    assert _camara(client, sid).status_code == 204
    assert _camara(client, sid, aceptado=False).status_code == 204
    assert _enviar(client, sid, [_ausente(), tecleo]).status_code == 204
    registro = store.get(sid).state.integridad
    assert [e.tipo for e in registro.eventos] == ["tecleo", "tecleo"] and registro.camara_descartados == 2


def test_eventos_camara_no_entran_al_informe(entorno):
    client, store, runtime = entorno
    runtime.camara = True
    sid = _crear(client)
    assert _camara(client, sid).status_code == 204
    assert _enviar(client, sid, [{"tipo": "camara", "t": 1, "estado": "activada"},
                                 _ausente(duracion_ms=9_999)]).status_code == 204
    assert len(store.get(sid).state.integridad.eventos) == 2
    informe = client.get(f"/evaluador/sesiones/{sid}", headers=CLAVE).json()["integridad"]
    assert informe["alertas"] == [] and informe["contexto"]["eventos"] == 0
    assert "camara" not in json.dumps(informe["contexto"])
    estado = client.get(f"/sesiones/{sid}/estado").json()
    assert estado.pop("camara_pendiente") is False  # lo único de cámara que el candidato recibe
    assert "camara" not in json.dumps(estado) and "rostro" not in json.dumps(estado)


def test_apagar_no_genera_alerta(entorno):
    client, _, runtime = entorno
    runtime.camara = True
    sid = _crear(client)
    assert _camara(client, sid).status_code == 204
    assert _enviar(client, sid, [{"tipo": "camara", "t": 1, "estado": "activada"},
                                 {"tipo": "camara", "t": 2, "estado": "apagada"}]).status_code == 204
    assert _camara(client, sid, aceptado=False).status_code == 204
    informe = client.get(f"/evaluador/sesiones/{sid}", headers=CLAVE).json()["integridad"]
    assert not informe["revision_humana"] and informe["alertas"] == []


def _sesion_completa(client, sid, codigo):
    client.put(f"/sesiones/{sid}/codigo", json={"codigo": codigo})
    pregunta = client.post(f"/sesiones/{sid}/entregar").json()["pregunta"]
    while pregunta is not None:
        pregunta = client.post(f"/sesiones/{sid}/respuestas", json={
            "texto": "Uso el cursor y manejo excepciones al recorrer cada página con cuidado.",
        }).json()["pregunta"]


def _con_reloj(runtime):
    reloj = [AHORA]
    runtime.clock = lambda: reloj[0]
    runtime.time_limit = timedelta(minutes=10)
    return reloj


@pytest.mark.parametrize("aceptado", [True, False])
def test_el_tiempo_empieza_al_decidir_sobre_la_camara(entorno, aceptado):
    # C2: el mismo tiempo con o sin cámara. Lo que tarda en leer la pantalla de la cámara no se
    # descuenta: antes el límite corría desde POST /sesiones y el servidor entregaba antes de lo
    # que mostraba el reloj del candidato.
    client, store, runtime = entorno
    runtime.camara = True
    reloj = _con_reloj(runtime)
    r = client.post("/sesiones", json={"consentimiento": True, "cv": DEMO_CV})
    client.headers["X-Sesion-Token"] = r.json()["token"]
    sid = r.json()["session_id"]
    assert r.json()["segundos_restantes"] is None  # todavía no corre
    reloj[0] += timedelta(minutes=3)
    assert client.get(f"/sesiones/{sid}/estado").json()["camara_pendiente"] is True
    assert client.get(f"/sesiones/{sid}/tiempo").json()["segundos_restantes"] is None
    assert _camara(client, sid, aceptado=aceptado).status_code == 204
    assert client.get(f"/sesiones/{sid}/tiempo").json()["segundos_restantes"] == 600
    assert client.get(f"/sesiones/{sid}/estado").json()["camara_pendiente"] is False
    eventos = store.get(sid).state.artifact.events
    assert [e.kind for e in eventos].count("time_start") == 1 and eventos[0].ts == AHORA + timedelta(minutes=3)
    # Una segunda decisión (apagar la cámara) no reinicia el reloj.
    reloj[0] += timedelta(minutes=4)
    assert _camara(client, sid, aceptado=False).status_code == 204
    assert client.get(f"/sesiones/{sid}/tiempo").json()["segundos_restantes"] == 360
    snap, vault = store.get(sid).snapshot()
    restaurada = type(store.get(sid)).restore(snap, vault, **runtime.session_kwargs())
    assert restaurada.camara_pendiente is False and restaurada.deadline == AHORA + timedelta(minutes=13)


def test_sin_decidir_el_reloj_arranca_a_los_5_minutos(entorno):
    # El enunciado ya viajó en POST /sesiones: esperar en la pantalla de la cámara no da tiempo extra.
    client, store, runtime = entorno
    runtime.camara = True
    reloj = _con_reloj(runtime)
    r = client.post("/sesiones", json={"consentimiento": True, "cv": DEMO_CV})
    client.headers["X-Sesion-Token"] = r.json()["token"]
    sid = r.json()["session_id"]
    reloj[0] += timedelta(minutes=8)
    assert client.get(f"/sesiones/{sid}/tiempo").json()["segundos_restantes"] == 600 - 180
    assert _camara(client, sid, aceptado=False).status_code == 204  # decidir tarde no lo reinicia
    assert client.get(f"/sesiones/{sid}/tiempo").json()["segundos_restantes"] == 420
    reloj[0] += timedelta(minutes=8)
    assert client.get(f"/sesiones/{sid}/estado").json()["fase"] == "entrevista"  # venció a los 15 min
    sesion = store.get(sid)
    [inicio] = [e for e in sesion.state.artifact.events if e.kind == "time_start"]
    assert inicio.ts == AHORA + timedelta(minutes=5)  # el instante del tope, no el de la llamada
    metricas = sesion.metrics()
    assert metricas["tiempo_usado_s"] == 600 and metricas["fraccion_tiempo_usado"] == 1.0


def test_entregar_sin_decidir_arranca_el_reloj_antes(entorno):
    client, store, runtime = entorno
    runtime.camara = True
    reloj = _con_reloj(runtime)
    r = client.post("/sesiones", json={"consentimiento": True, "cv": DEMO_CV})
    client.headers["X-Sesion-Token"] = r.json()["token"]
    sid = r.json()["session_id"]
    reloj[0] += timedelta(minutes=2)
    assert client.post(f"/sesiones/{sid}/entregar").status_code == 200
    sesion = store.get(sid)
    assert sesion.camara_pendiente is False
    tipos = [e.kind for e in sesion.state.artifact.events]
    assert tipos.count("time_start") == 1 and "time_start" in tipos  # registrado antes de la entrega
    assert sesion.metrics()["tiempo_usado_s"] == 0


def test_sin_camara_el_tiempo_corre_desde_el_inicio(entorno):
    client, _, runtime = entorno
    reloj = _con_reloj(runtime)
    r = client.post("/sesiones", json={"consentimiento": True, "cv": DEMO_CV})
    client.headers["X-Sesion-Token"] = r.json()["token"]
    assert r.json()["segundos_restantes"] == 600
    reloj[0] += timedelta(minutes=3)
    assert client.get(f"/sesiones/{r.json()['session_id']}/tiempo").json()["segundos_restantes"] == 420


def test_puntaje_identico_con_y_sin_camara(entorno):
    client, _, runtime = entorno
    runtime.camara = True
    codigo = (EXERCISES_DIR / "EJ-001/reference_solution.py").read_text(encoding="utf-8")
    resultados, llamadas, informes = [], [], []
    for modo in ("sin_camara", "camara_sin_eventos", "camara_con_alertas"):
        runtime.llm = FakeLLM()
        sid = _crear(client)
        if modo != "sin_camara":
            assert _camara(client, sid, nivel="orientacion").status_code == 204
        if modo == "camara_con_alertas":
            # 12 000 ms: el reloj del fixture está congelado y el rango admite la sesión abierta + 60 s.
            assert _enviar(client, sid, [_ausente(duracion_ms=12_000),
                                         {"tipo": "mas_de_un_rostro", "t": 9, "duracion_ms": 4000},
                                         _orientacion("cabeza_girada", t=10),
                                         _orientacion("mirada_fuera", t=11)]).status_code == 204
        else:
            assert _camara(client, sid, aceptado=False).status_code == 204
        _sesion_completa(client, sid, codigo)
        r = client.post(f"/evaluador/sesiones/{sid}/cerrar", headers=CLAVE)
        assert r.status_code == 200
        resultados.append({k: r.json()[k] for k in ("s1", "s2", "s3", "puntaje")})
        llamadas.append([c["messages"] for c in runtime.llm.calls if c["role"] == "judge"])
        informes.append(client.get(f"/evaluador/sesiones/{sid}", headers=CLAVE).json()["integridad"])
    assert resultados[0] == resultados[1] == resultados[2]
    assert llamadas[0] == llamadas[1] == llamadas[2]
    camara = [{a["regla"] for a in i["alertas"] if a["regla"][:3] in {"R7_", "R8_", "R9_", "R10"}}
              for i in informes]
    # R7 (20/11), R9 y R10 (21/11) son solo contexto; solo R8 alerta.
    assert camara == [set(), set(), {"R8_mas_de_un_rostro"}]
    for clave in ("r7_rostro_ausente", "r9_cabeza_girada", "r10_mirada_fuera"):
        assert informes[2]["contexto"][clave]["episodios"] == 1


def test_motivos_de_la_lista_no_delatan_la_camara(entorno):
    # A-17: R7 es contexto, no motivo. Una sesión con cámara y sin R8 se lista igual que una sin
    # cámara; con R8, el motivo es el de la alerta y nada más.
    client, _, runtime = entorno
    runtime.camara = True
    sin = _crear(client)
    assert _camara(client, sin, aceptado=False).status_code == 204
    con = _crear(client)
    assert _camara(client, con).status_code == 204
    assert _enviar(client, con, [{"tipo": "camara", "t": 1, "estado": "activada"},
                                 _ausente(duracion_ms=60_000)]).status_code == 204
    r8 = _crear(client)
    assert _camara(client, r8).status_code == 204
    assert _enviar(client, r8, [{"tipo": "mas_de_un_rostro", "t": 9, "duracion_ms": 4000}]).status_code == 204
    resumen = {s.pop("session_id"): s for s in client.get("/evaluador/sesiones", headers=CLAVE).json()}
    assert resumen[sin] == resumen[con]  # mismas claves y valores (el reloj de prueba es fijo)
    assert not resumen[con]["revision_humana"] and resumen[con]["motivos_revision"] == []
    assert resumen[r8]["motivos_revision"] == ["Más de un rostro en cuadro durante 4 s (R8)"]
    texto = json.dumps([resumen[sin], resumen[con]]).lower()
    assert "camara" not in texto and "cámara" not in texto and "rostro" not in texto


def test_motivo_r1_con_una_sola_linea_va_en_singular(entorno):
    client, _, _ = entorno
    sid = _crear(client)
    assert _enviar(client, sid, [_pegado("y" * 250)]).status_code == 204
    [resumen] = client.get("/evaluador/sesiones", headers=CLAVE).json()
    assert resumen["motivos_revision"] == ["Pegado externo de 250 caracteres (1 línea) en el editor (R1)"]


def test_alerta_de_camara_trae_la_nota_del_detector(entorno):
    from nomos.integridad import NOTA_DETECTOR
    client, _, runtime = entorno
    runtime.camara = True
    sid = _crear(client)
    assert _camara(client, sid).status_code == 204
    assert _enviar(client, sid, [_ausente(), {"tipo": "mas_de_un_rostro", "t": 9,
                                              "duracion_ms": 3000}]).status_code == 204
    integridad = client.get(f"/evaluador/sesiones/{sid}", headers=CLAVE).json()["integridad"]
    alertas = {a["regla"]: a for a in integridad["alertas"]}
    assert set(alertas) == {"R8_mas_de_un_rostro"} and NOTA_DETECTOR in alertas["R8_mas_de_un_rostro"]["notas"]
    # R7 no alerta: va al contexto del evaluador con la misma nota del detector.
    r7 = integridad["contexto"]["r7_rostro_ausente"]
    assert r7["nota"] == NOTA_DETECTOR and r7["detalle"] == [{"t_cliente": 5, "duracion_ms": 10_000}]
    assert "94.7-100 %" in NOTA_DETECTOR and "92.5-100 %" in NOTA_DETECTOR


def test_alerta_r8_trae_su_nota(entorno):
    from nomos.integridad import NOTA_DETECTOR, NOTA_R8
    client, _, runtime = entorno
    runtime.camara = True
    sid = _crear(client)
    assert _camara(client, sid).status_code == 204
    assert _enviar(client, sid, [{"tipo": "mas_de_un_rostro", "t": 9, "duracion_ms": 3000}]).status_code == 204
    [alerta] = client.get(f"/evaluador/sesiones/{sid}", headers=CLAVE).json()["integridad"]["alertas"]
    assert alerta["regla"] == "R8_mas_de_un_rostro" and alerta["notas"] == [NOTA_DETECTOR, NOTA_R8]
    assert NOTA_R8 == "Otra persona en cuadro no prueba que haya recibido ayuda."


def test_revision_requiere_clave_de_evaluador(entorno):
    client, store, _ = entorno
    sid = _crear(client)
    ruta = f"/evaluador/sesiones/{sid}/integridad/revision"
    assert client.post(ruta, json={"decision": "descartada", "nota": "x"}).status_code == 403
    assert client.post(ruta, json={"decision": "descartada"},
                       headers={"X-Evaluador-Clave": "otra"}).status_code == 403
    assert client.post(ruta, json={"decision": "borrar"}, headers=CLAVE).status_code == 422
    assert client.post(ruta, json={"decision": "confirmada", "nota": "x" * 1001},
                       headers=CLAVE).status_code == 422
    assert store.get(sid).state.integridad.revision is None


def test_la_revision_queda_en_el_registro(entorno):
    client, store, runtime = entorno
    sid = _crear(client)
    assert [s["revisada"] for s in client.get("/evaluador/sesiones", headers=CLAVE).json()] == [False]
    r = client.post(f"/evaluador/sesiones/{sid}/integridad/revision",
                    json={"decision": "descartada", "nota": "Mala luz al inicio"}, headers=CLAVE)
    assert r.status_code == 204
    revision = {"decision": "descartada", "nota": "Mala luz al inicio", "fecha": AHORA.isoformat()}
    assert store.get(sid).state.integridad.revision == revision
    assert client.get(f"/evaluador/sesiones/{sid}", headers=CLAVE).json()["integridad"]["revision"] == revision
    assert [s["revisada"] for s in client.get("/evaluador/sesiones", headers=CLAVE).json()] == [True]
    snap, vault = store.get(sid).snapshot()
    assert type(store.get(sid)).restore(snap, vault, **runtime.session_kwargs()).state.integridad.revision == revision
    assert "Mala luz" not in client.get(f"/sesiones/{sid}/estado").text


def test_una_segunda_revision_no_borra_la_primera(entorno):
    """C3: la revisión «queda en el registro»; la vigente es la última y el historial sobrevive al reinicio."""
    client, store, runtime = entorno
    sid = _crear(client)
    ruta = f"/evaluador/sesiones/{sid}/integridad/revision"
    for decision, nota in (("confirmada", "Primera mirada"), ("descartada", "Mala luz al inicio")):
        assert client.post(ruta, json={"decision": decision, "nota": nota}, headers=CLAVE).status_code == 204
    historial = [{"decision": "confirmada", "nota": "Primera mirada", "fecha": AHORA.isoformat()},
                 {"decision": "descartada", "nota": "Mala luz al inicio", "fecha": AHORA.isoformat()}]
    informe = client.get(f"/evaluador/sesiones/{sid}", headers=CLAVE).json()["integridad"]
    assert informe["revisiones"] == historial and informe["revision"] == historial[-1]
    snap, vault = store.get(sid).snapshot()
    restaurada = type(store.get(sid)).restore(snap, vault, **runtime.session_kwargs()).state.integridad
    assert restaurada.revisiones == historial and restaurada.revision == historial[-1]
    assert "Primera mirada" not in client.get(f"/sesiones/{sid}/estado").text


def test_revision_no_cambia_el_puntaje(entorno):
    client, _, runtime = entorno
    runtime.camara = True
    codigo = (EXERCISES_DIR / "EJ-001/reference_solution.py").read_text(encoding="utf-8")
    resultados = []
    for revisar in (False, True):
        runtime.llm = FakeLLM()
        sid = _crear(client)
        assert _camara(client, sid).status_code == 204
        assert _enviar(client, sid, [_ausente(duracion_ms=12_000),
                                     {"tipo": "mas_de_un_rostro", "t": 9, "duracion_ms": 4000}]).status_code == 204
        _sesion_completa(client, sid, codigo)
        if revisar:
            assert client.post(f"/evaluador/sesiones/{sid}/integridad/revision",
                               json={"decision": "confirmada", "nota": "n"}, headers=CLAVE).status_code == 204
        r = client.post(f"/evaluador/sesiones/{sid}/cerrar", headers=CLAVE).json()
        resultados.append({k: r[k] for k in ("s1", "s2", "s3", "puntaje")})
    assert resultados[0] == resultados[1]


def test_purga_borra_los_eventos_de_camara_y_la_revision(entorno, tmp_path):
    from nomos.api.store import SqliteStore
    from nomos.purga import purgar_sesion

    client, store, runtime = entorno
    runtime.camara = True
    sid = _crear(client)
    assert _camara(client, sid, nivel="orientacion").status_code == 204
    assert _enviar(client, sid, [_ausente(duracion_ms=12_345), _orientacion("cabeza_girada", 23_456),
                                 _orientacion("mirada_fuera", 34_567)]).status_code == 204
    client.post(f"/evaluador/sesiones/{sid}/integridad/revision",
                json={"decision": "confirmada", "nota": "NOTA_DEL_EVALUADOR"}, headers=CLAVE)
    runs = tmp_path / "runs_purga"
    sqlite = SqliteStore(runs / "sesiones.sqlite", runs / "boveda.sqlite", runtime.session_kwargs, secreto=None)
    sqlite.put(store.get(sid))
    antes = (runs / "sesiones.sqlite").read_bytes()
    datos = (b"12345", b"23456", b"34567", b"NOTA_DEL_EVALUADOR", VERSION_CAMARA.encode(), b"rostro_ausente",
             b"cabeza_girada", b"mirada_fuera", b"orientacion")
    assert all(dato in antes for dato in datos)
    purgar_sesion(runs, sid, runs / "llm.jsonl", runs / "cache")
    despues = (runs / "sesiones.sqlite").read_bytes()
    for dato in datos:
        assert dato not in despues


@pytest.mark.parametrize("t,estado", [(-1, 422), (2**53 + 1, 422), (0, 204), (2**53, 204)])
def test_t_cliente_acotado_no_muta_si_es_invalido(entorno, t, estado):
    client, store, _ = entorno
    sid = _crear(client)
    assert _enviar(client, sid, [{**_pegado(), "t": t}]).status_code == estado
    assert len(store.get(sid).state.integridad.eventos) == (1 if estado == 204 else 0)


@pytest.mark.parametrize("ruta,cuerpo", [
    ("/sesiones", {"cv": {"secreto": "NO_REFLEJAR"}}),
    ("/sesiones/inexistente/codigo", {"codigo": {"secreto": "NO_REFLEJAR"}}),
    ("/sesiones/inexistente/respuestas", {"texto": {"secreto": "NO_REFLEJAR"}}),
    ("/sesiones/inexistente/integridad", {"eventos": [{"tipo": "NO_REFLEJAR"}]}),
])
def test_422_de_cualquier_ruta_no_refleja_input(entorno, ruta, cuerpo):
    client, _, _ = entorno
    respuesta = client.request("PUT" if ruta.endswith("/codigo") else "POST", ruta, json=cuerpo)
    assert respuesta.status_code == 422
    assert "NO_REFLEJAR" not in respuesta.text
    assert all(set(e) == {"loc", "msg", "type"} for e in respuesta.json()["detail"])
