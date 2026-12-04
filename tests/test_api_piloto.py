"""Lo que el piloto agrega a la API: token de sesión, retomar, límite de tiempo, SQLite y la
revisión del evaluador. LLM falso, reloj falso, sin Docker ni NER."""

import json
import sqlite3
import threading
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from nomos.api.main import app
from nomos.api.sessions import InMemoryStore, Runtime, get_runtime, get_store
from nomos.api.store import SqliteStore
from nomos.orchestrator.demo import DEMO_CV, FakeLLM

CLAVE = {"X-Evaluador-Clave": "clave-de-prueba"}
IDENTIDAD = ("Quispe", "maria.quispe", "987 654 321", "San Juan de Lurigancho",
             "Universidad Nacional de Ingeniería")


class Reloj:
    def __init__(self) -> None:
        self.ahora = datetime(2026, 10, 1, 9, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.ahora

    def avanzar(self, **kw) -> None:
        self.ahora += timedelta(**kw)


def _entorno(tmp_path, store_de):
    reloj = Reloj()
    runtime = Runtime(
        llm=FakeLLM(), models={"anonymizer": "falso", "assistant": "falso", "judge": "falso"},
        evaluator_key="clave-de-prueba", use_docker=False, use_ner=False, runs_dir=tmp_path,
        time_limit=timedelta(minutes=90), clock=reloj,
    )
    store = store_de(runtime)
    app.dependency_overrides[get_runtime] = lambda: runtime
    app.dependency_overrides[get_store] = lambda: store
    return TestClient(app), store, reloj


@pytest.fixture
def memoria(tmp_path):
    yield _entorno(tmp_path, lambda _: InMemoryStore())
    app.dependency_overrides.clear()


@pytest.fixture
def sqlite(tmp_path):
    yield _entorno(
        tmp_path,
        lambda rt: SqliteStore(tmp_path / "sesiones.sqlite", tmp_path / "boveda.sqlite", rt.session_kwargs),
    )
    app.dependency_overrides.clear()


def _crear(client) -> tuple[str, dict]:
    r = client.post("/sesiones", json={
        "consentimiento": True, "cv": DEMO_CV, "demografia": {"gender": "femenino", "surname_origin": "andino"},
    })
    assert r.status_code == 201
    return r.json()["session_id"], {"X-Sesion-Token": r.json()["token"]}


# --- Token ------------------------------------------------------------------------------------


def test_sin_el_token_no_se_toca_la_sesion(memoria):
    client, _, _ = memoria
    sid, token = _crear(client)
    _, otro = _crear(client)
    for headers in ({}, {"X-Sesion-Token": "inventado"}, otro):
        assert client.get(f"/sesiones/{sid}/estado", headers=headers).status_code == 403
        assert client.put(f"/sesiones/{sid}/codigo", json={"codigo": "x"}, headers=headers).status_code == 403
        assert client.post(f"/sesiones/{sid}/entregar", headers=headers).status_code == 403
    assert client.get(f"/sesiones/{sid}/estado", headers=token).status_code == 200


def test_solo_se_guarda_el_hash_del_token(sqlite, tmp_path):
    client, _, _ = sqlite
    _, token = _crear(client)
    crudo = (tmp_path / "sesiones.sqlite").read_bytes() + (tmp_path / "boveda.sqlite").read_bytes()
    assert token["X-Sesion-Token"].encode() not in crudo


# --- Retomar ----------------------------------------------------------------------------------


def test_retomar_devuelve_solo_lo_que_el_candidato_ya_vio(memoria):
    client, _, _ = memoria
    sid, token = _crear(client)
    client.post(f"/sesiones/{sid}/asistente", json={"texto": "¿Cómo pagino?"}, headers=token)
    client.put(f"/sesiones/{sid}/codigo", json={"codigo": "import time\n"}, headers=token)

    r = client.get(f"/sesiones/{sid}/estado", headers=token)
    estado = r.json()
    assert estado["fase"] == "ejercicio"
    assert estado["codigo"] == "import time\n"
    assert estado["modo"] == "api_viva"
    assert [m["autor"] for m in estado["chat"]] == ["yo", "ia"]
    assert estado["chat"][0]["texto"] == "¿Cómo pagino?"
    assert estado["segundos_restantes"] == 90 * 60
    for dato in ("puntaje", "senales", "perfil", "plan", "demografia", *IDENTIDAD):
        assert dato not in r.text, dato


def test_retomar_en_la_entrevista_devuelve_la_pregunta_pendiente(memoria):
    client, _, _ = memoria
    sid, token = _crear(client)
    pregunta = client.post(f"/sesiones/{sid}/entregar", headers=token).json()["pregunta"]
    estado = client.get(f"/sesiones/{sid}/estado", headers=token).json()
    assert estado["fase"] == "entrevista" and estado["pregunta"] == pregunta
    assert estado["segundos_restantes"] == 0


# --- Sugerencias de A3: una sola decisión por sugerencia --------------------------------------


def _kinds(store, sid) -> list[str]:
    return [e.kind for e in store.get(sid).state.artifact.events]


def test_un_segundo_descarte_da_409_y_no_duplica_el_reject(memoria):
    client, store, _ = memoria
    sid, token = _crear(client)
    client.post(f"/sesiones/{sid}/asistente", json={"texto": "¿Cómo pagino?"}, headers=token)
    assert client.post(f"/sesiones/{sid}/sugerencia/rechazar", headers=token).status_code == 204
    r = client.post(f"/sesiones/{sid}/sugerencia/rechazar", headers=token)
    assert r.status_code == 409 and "pendiente" in r.json()["detail"]
    assert _kinds(store, sid).count("reject") == 1


def test_sin_sugerencia_no_se_puede_descartar(memoria):
    client, store, _ = memoria
    sid, token = _crear(client)
    assert client.post(f"/sesiones/{sid}/sugerencia/rechazar", headers=token).status_code == 409
    assert "reject" not in _kinds(store, sid)


def test_descartar_despues_de_insertar_da_409(memoria):
    client, store, _ = memoria
    sid, token = _crear(client)
    client.post(f"/sesiones/{sid}/asistente", json={"texto": "¿Cómo pagino?"}, headers=token)
    insertar = {"codigo": "import time\n", "origen": "ia"}
    assert client.put(f"/sesiones/{sid}/codigo", json=insertar, headers=token).status_code == 204
    # Otro bloque de la misma respuesta se puede insertar igual: no se bloquea.
    insertar = {"codigo": "import time\nimport json\n", "origen": "ia"}
    assert client.put(f"/sesiones/{sid}/codigo", json=insertar, headers=token).status_code == 204
    assert client.post(f"/sesiones/{sid}/sugerencia/rechazar", headers=token).status_code == 409
    kinds = _kinds(store, sid)
    assert kinds.count("accept") == 2 and "reject" not in kinds

    # Una respuesta nueva vuelve a dejar una sugerencia pendiente.
    client.post(f"/sesiones/{sid}/asistente", json={"texto": "¿Y los reintentos?"}, headers=token)
    assert client.post(f"/sesiones/{sid}/sugerencia/rechazar", headers=token).status_code == 204


def test_estado_marca_las_sugerencias_decididas(memoria):
    client, _, _ = memoria
    sid, token = _crear(client)
    client.post(f"/sesiones/{sid}/asistente", json={"texto": "uno"}, headers=token)
    client.post(f"/sesiones/{sid}/sugerencia/rechazar", headers=token)
    client.post(f"/sesiones/{sid}/asistente", json={"texto": "dos"}, headers=token)
    client.put(f"/sesiones/{sid}/codigo", json={"codigo": "x = 1\n", "origen": "ia"}, headers=token)
    client.post(f"/sesiones/{sid}/asistente", json={"texto": "tres"}, headers=token)

    chat = client.get(f"/sesiones/{sid}/estado", headers=token).json()["chat"]
    assert [m["autor"] for m in chat] == ["yo", "ia"] * 3
    assert [m["decidida"] for m in chat if m["autor"] == "ia"] == [True, True, False]
    assert all(m["decidida"] is None for m in chat if m["autor"] == "yo")


def test_la_sugerencia_decidida_sobrevive_al_reinicio(sqlite, tmp_path):
    client, _, _ = sqlite
    sid, token = _crear(client)
    client.post(f"/sesiones/{sid}/asistente", json={"texto": "hola"}, headers=token)
    assert client.post(f"/sesiones/{sid}/sugerencia/rechazar", headers=token).status_code == 204

    # Un almacén nuevo sobre los mismos archivos = la API reiniciada.
    runtime = app.dependency_overrides[get_runtime]()
    nuevo = SqliteStore(tmp_path / "sesiones.sqlite", tmp_path / "boveda.sqlite", runtime.session_kwargs)
    app.dependency_overrides[get_store] = lambda: nuevo
    chat = client.get(f"/sesiones/{sid}/estado", headers=token).json()["chat"]
    assert [m["decidida"] for m in chat if m["autor"] == "ia"] == [True]
    assert client.post(f"/sesiones/{sid}/sugerencia/rechazar", headers=token).status_code == 409
    assert _kinds(nuevo, sid).count("reject") == 1


# --- Límite de tiempo -------------------------------------------------------------------------


def test_al_vencer_el_tiempo_se_entrega_lo_ultimo_guardado(memoria):
    client, store, reloj = memoria
    sid, token = _crear(client)
    client.put(f"/sesiones/{sid}/codigo", json={"codigo": "version = 1\n"}, headers=token)
    reloj.avanzar(minutes=30)
    assert client.get(f"/sesiones/{sid}/tiempo", headers=token).json() == {"segundos_restantes": 60 * 60}

    reloj.avanzar(minutes=60)
    r = client.put(f"/sesiones/{sid}/codigo", json={"codigo": "version = 2\n"}, headers=token)
    assert r.status_code == 409 and "tiempo" in r.json()["detail"]

    estado = client.get(f"/sesiones/{sid}/estado", headers=token).json()
    assert estado["fase"] == "entrevista" and estado["pregunta"]
    assert estado["segundos_restantes"] == 0
    session = store.get(sid)
    assert session.state.artifact.final_code == "version = 1\n"
    kinds = [e.kind for e in session.state.artifact.events]
    assert kinds[0] == "time_start" and kinds.count("time_expired") == 1
    # La entrevista no tiene límite: se sigue respondiendo.
    r = client.post(f"/sesiones/{sid}/respuestas", json={"texto": "Uso el cursor."}, headers=token)
    assert r.status_code == 200


def test_el_vencimiento_se_nota_tambien_sin_peticiones_del_candidato(memoria):
    client, _, reloj = memoria
    sid, _ = _crear(client)
    reloj.avanzar(minutes=91)
    lista = client.get("/evaluador/sesiones", headers=CLAVE).json()
    assert [(s["session_id"], s["fase"]) for s in lista] == [(sid, "entrevista")]


# --- SQLite: persistencia y bóveda aparte -----------------------------------------------------


def test_sqlite_sobrevive_al_reinicio_y_separa_la_boveda(sqlite, tmp_path):
    client, _, _ = sqlite
    sid, token = _crear(client)
    client.post(f"/sesiones/{sid}/asistente", json={"texto": "hola"}, headers=token)
    # La API viva guarda estado: la 1.ª petición a la página 2 da 429 y la siguiente 200.
    pagina2 = {"ruta": "/orders", "params": {"limit": 100, "cursor": "c2"}}
    client.post(f"/sesiones/{sid}/explorar", json={"ruta": "/orders", "params": {"limit": 100}}, headers=token)
    assert client.post(f"/sesiones/{sid}/explorar", json=pagina2, headers=token).json()["status"] == 429

    # Un almacén nuevo sobre los mismos archivos = la API reiniciada.
    runtime = app.dependency_overrides[get_runtime]()
    nuevo = SqliteStore(tmp_path / "sesiones.sqlite", tmp_path / "boveda.sqlite", runtime.session_kwargs)
    app.dependency_overrides[get_store] = lambda: nuevo
    assert client.post(f"/sesiones/{sid}/explorar", json=pagina2, headers=token).json()["status"] == 200
    assert [m["autor"] for m in client.get(f"/sesiones/{sid}/estado", headers=token).json()["chat"]] == ["yo", "ia"]

    # Recorrido completo después del reinicio: el juez necesita el registro del Desesgador.
    r = client.post(f"/sesiones/{sid}/entregar", headers=token)
    while r.json()["pregunta"] is not None:
        r = client.post(f"/sesiones/{sid}/respuestas", json={"texto": "Sigo el cursor."}, headers=token)
    assert client.post(f"/evaluador/sesiones/{sid}/cerrar", headers=CLAVE).status_code == 200

    sesiones = (tmp_path / "sesiones.sqlite").read_bytes().decode("utf-8", "ignore")
    for dato in (*IDENTIDAD, "femenino", "andino"):
        assert dato not in sesiones, dato
    with sqlite3.connect(tmp_path / "boveda.sqlite") as db:
        boveda = json.loads(db.execute("SELECT datos FROM boveda").fetchone()[0])
    assert boveda["demografia"]["gender"] == "femenino"
    assert any("Quispe" in valor for _, valor in boveda["borrado_del_cv"])


def test_la_boveda_no_puede_compartir_archivo(tmp_path):
    with pytest.raises(ValueError):
        SqliteStore(tmp_path / "x.sqlite", tmp_path / "x.sqlite", dict)


def test_peticiones_simultaneas_no_pierden_eventos(sqlite):
    client, store, _ = sqlite
    sid, token = _crear(client)

    def guardar(i: int) -> None:
        r = client.put(f"/sesiones/{sid}/codigo", json={"codigo": f"x = {i}\n"}, headers=token)
        assert r.status_code == 204

    hilos = [threading.Thread(target=guardar, args=(i,)) for i in range(12)]
    for h in hilos:
        h.start()
    for h in hilos:
        h.join()
    kinds = [e.kind for e in store.get(sid).state.artifact.events]
    assert kinds.count("edit") == 12


# --- Evaluador --------------------------------------------------------------------------------


def test_la_revision_del_evaluador_pide_clave_y_no_trae_identidad(memoria):
    client, _, _ = memoria
    sid, token = _crear(client)
    client.post(f"/sesiones/{sid}/asistente", json={"texto": "hola"}, headers=token)
    assert client.get("/evaluador/sesiones").status_code == 403
    assert client.get(f"/evaluador/sesiones/{sid}").status_code == 403
    # El token del candidato no abre las rutas del evaluador.
    assert client.get(f"/evaluador/sesiones/{sid}", headers=token).status_code == 403

    r = client.get(f"/evaluador/sesiones/{sid}", headers=CLAVE)
    assert r.status_code == 200
    assert r.json()["fase"] == "ejercicio" and r.json()["vence"]
    for dato in (*IDENTIDAD, "femenino", "andino", "token"):
        assert dato not in r.text, dato


# --- Vacante ----------------------------------------------------------------------------------


def test_crear_sesion_con_vacante_usa_esa_vacante(memoria):
    client, store, _ = memoria
    r = client.post("/sesiones", json={"consentimiento": True, "cv": DEMO_CV, "vacante_id": "VAC-002"})
    assert r.status_code == 201
    sid = r.json()["session_id"]
    assert store.get(sid).state.vacancy.id == "VAC-002"
    registro = client.get(f"/evaluador/sesiones/{sid}", headers=CLAVE).json()
    assert registro["plan"]["seleccion"] is not None
    assert "vacancy" in registro["vistas"]["planner"]


def test_sin_vacante_la_sesion_no_lleva_vacante(memoria):
    client, store, _ = memoria
    sid, _ = _crear(client)
    assert store.get(sid).state.vacancy is None


def test_vacante_desconocida_da_422_y_no_crea_sesion(memoria):
    client, store, _ = memoria
    r = client.post("/sesiones", json={"consentimiento": True, "cv": DEMO_CV, "vacante_id": "VAC-999"})
    assert r.status_code == 422
    assert "VAC-999" in r.json()["detail"]
    assert store.ids() == []


def test_la_respuesta_del_candidato_no_trae_plan_ni_seleccion(memoria):
    client, _, _ = memoria
    body = client.post("/sesiones", json={"consentimiento": True, "cv": DEMO_CV, "vacante_id": "VAC-001"}).json()
    assert not {"plan", "seleccion", "perfil", "vacante"} & set(body)


def test_la_lista_de_vacantes_solo_trae_id_y_titulo(memoria):
    client, _, _ = memoria
    r = client.get("/vacantes")
    assert r.status_code == 200
    assert [v["id"] for v in r.json()] == ["VAC-001", "VAC-002", "VAC-003", "VAC-004"]
    assert all(set(v) == {"id", "titulo"} for v in r.json())
