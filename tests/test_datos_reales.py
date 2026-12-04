"""Modo de datos reales (docs/protocolo_datos_reales.md, T1–T4): A1 sin LLM, bóveda cifrada,
hashes con HMAC y purga con acta. LLM falso, sin Docker ni NER; todo en directorios temporales
(la purga NUNCA se ejecuta sobre runs/ real)."""

import hashlib
import json
import sqlite3

import pytest
from cryptography.fernet import InvalidToken
from fastapi import HTTPException
from fastapi.testclient import TestClient

from nomos.agents import anonymizer
from nomos.api.main import app
from nomos.api.sessions import InMemoryStore, Runtime, get_runtime, get_store
from nomos.api.store import SqliteStore
from nomos.debias.determinista import llm_determinista
from nomos.debias.pipeline import desesgar
from nomos.orchestrator.demo import DEMO_CV, FakeLLM
from nomos.orchestrator.live import LiveSession
from nomos.orchestrator.session import _write_records
from nomos.orchestrator.state import Demographics, SessionState
from nomos.scoring.weights import HierarchicalWeights
from nomos.secreto import SecretoFaltante, descifrar

SECRETO = b"clave-de-prueba-de-al-menos-32-bytes!!"
OTRO = b"otra-clave-de-prueba-de-32-bytes-o-mas"
CLAVE = {"X-Evaluador-Clave": "clave-de-prueba"}
# CV con secciones (el paso 4 determinista solo lee secciones con encabezado).
CV_SECCIONES = """María Quispe Mamani
maria.quispe@correo.example · 987 654 321 · San Juan de Lurigancho
Experiencia:
- Desarrolladora backend en una startup de logística (8 meses)
Habilidades: Python, FastAPI, PostgreSQL, Docker, APIs REST
Proyectos:
- API de pedidos (FastAPI, PostgreSQL)
Formación:
Egresada de Ingeniería de Sistemas, Universidad Nacional de Ingeniería (2025)."""
CV_SIN_TECNICO = "María Quispe Mamani\nMe gusta leer y el ajedrez. Soy puntual y responsable."
# Fragmentos del CV, crudos y tras la redacción: ninguno puede llegar a un LLM.
FRAGMENTOS_CV = ("Quispe", "maria.quispe", "987 654 321", "startup de logística",
                 "Ingeniería de Sistemas")
OTRO_CV = DEMO_CV.replace("María Quispe Mamani", "Rosa Flores Huamán").replace(
    "maria.quispe", "rosa.flores")


class LLMVigilado(FakeLLM):
    """Falla si recibe el rol anonymizer o cualquier fragmento del CV."""

    def chat(self, *, role, model, messages, json_mode=False, session_id=None) -> str:
        texto = json.dumps(messages, ensure_ascii=False)
        if role == "anonymizer" or any(f in texto for f in FRAGMENTOS_CV):
            raise AssertionError(f"El CV llegó a un LLM (rol {role})")
        return super().chat(role=role, model=model, messages=messages, json_mode=json_mode,
                            session_id=session_id)


def _cliente(tmp_path, *, a1_local: bool):
    runtime = Runtime(
        llm=LLMVigilado(), models={"anonymizer": "local:determinista", "assistant": "falso", "judge": "falso"},
        evaluator_key="clave-de-prueba", use_docker=False, use_ner=False, runs_dir=tmp_path,
        a1_local=a1_local, secreto=SECRETO,
    )
    store = InMemoryStore()
    app.dependency_overrides[get_runtime] = lambda: runtime
    app.dependency_overrides[get_store] = lambda: store
    return TestClient(app)


@pytest.fixture
def limpiar():
    yield
    app.dependency_overrides.clear()
    get_runtime.cache_clear()


# --- T1: A1 determinista en modo real ---------------------------------------------------------


def test_modo_real_ningun_llm_recibe_el_cv(tmp_path, limpiar):
    client = _cliente(tmp_path, a1_local=True)
    r = client.post("/sesiones", json={"consentimiento": True, "cv": CV_SECCIONES})
    assert r.status_code == 201
    sid, token = r.json()["session_id"], {"X-Sesion-Token": r.json()["token"]}
    client.post(f"/sesiones/{sid}/asistente", json={"texto": "¿Cómo pagino?"}, headers=token)
    r = client.post(f"/sesiones/{sid}/entregar", headers=token)
    while r.json()["pregunta"] is not None:
        r = client.post(f"/sesiones/{sid}/respuestas", json={"texto": "Sigo el cursor."}, headers=token)
    assert client.post(f"/evaluador/sesiones/{sid}/cerrar", headers=CLAVE).status_code == 200


def test_sin_a1_local_el_vigilante_detecta_el_cv(tmp_path, limpiar):
    # Control: el mismo vigilante falla con el anonimizador LLM de siempre.
    client = _cliente(tmp_path, a1_local=False)
    with pytest.raises(AssertionError, match="anonymizer"):
        client.post("/sesiones", json={"consentimiento": True, "cv": DEMO_CV})


def test_modo_real_rechaza_un_perfil_vacio_en_vez_de_evaluar_a_ciegas(tmp_path, limpiar):
    client = _cliente(tmp_path, a1_local=True)
    # Sin nada técnico en ningún lado (P1.4: un CV sin encabezados ya no da perfil vacío).
    r = client.post("/sesiones", json={"consentimiento": True, "cv": CV_SIN_TECNICO})
    assert r.status_code == 422
    assert "perfil" in r.json()["detail"] and "técnica" in r.json()["detail"]


def test_el_registro_marca_el_perfil_vacio():
    assert desesgar(CV_SIN_TECNICO, llm_determinista, use_ner=False).registro.perfil_vacio is True
    assert desesgar(DEMO_CV, llm_determinista, use_ner=False).registro.perfil_vacio is False
    assert desesgar(CV_SECCIONES, llm_determinista, use_ner=False).registro.perfil_vacio is False


def _entorno_real(monkeypatch, tmp_path, **env):
    monkeypatch.chdir(tmp_path)  # sin el .env del repo
    clave = tmp_path / "secreto.key"
    clave.write_bytes(SECRETO)
    base = {"MODO_DATOS_REALES": "1", "NOMOS_SECRETO_ARCHIVO": str(clave), "LLM_PERMITIDOS_PII": "",
            "LLM_POLITICA_MODO": "bloquear", "MODEL_ASSISTANT": "m/asistente", "MODEL_JUDGE": "m/juez",
            "MODEL_ANONYMIZER": "", "NOMOS_DEMO": "0", "NOMOS_SECRETO": "", "LLM_API_KEY": "falsa",
            "SESSION_STORE": "sqlite", "NEO4J_PASSWORD": "", "INTEGRIDAD_CAMARA": "0"}
    for k, v in {**base, **env}.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr("nomos.debias.detect.ner_available", lambda: True)
    get_runtime.cache_clear()


def test_modo_real_arranca_con_a1_local_y_secreto(monkeypatch, tmp_path, limpiar):
    _entorno_real(monkeypatch, tmp_path)
    runtime = get_runtime()
    assert runtime.a1_local is True
    assert runtime.secreto == SECRETO
    assert runtime.models["anonymizer"] == "local:determinista"


@pytest.mark.parametrize("env, motivo", [
    ({"LLM_PERMITIDOS_PII": "openai/"}, "LLM_PERMITIDOS_PII"),
    ({"LLM_POLITICA_MODO": "advertir"}, "LLM_POLITICA_MODO"),
    ({"NOMOS_DEMO": "1"}, "NOMOS_DEMO"),
    ({"NOMOS_SECRETO_ARCHIVO": "no-existe.key"}, "NOMOS_SECRETO"),
    ({"SESSION_STORE": "memoria"}, "SESSION_STORE"),  # F3-API-02: un reinicio borraría sesiones
])
def test_modo_real_no_arranca_si_falta_una_condicion(monkeypatch, tmp_path, limpiar, env, motivo):
    _entorno_real(monkeypatch, tmp_path, **env)
    with pytest.raises(HTTPException) as exc:
        get_runtime()
    assert exc.value.status_code == 503 and motivo in exc.value.detail
    # F3-API-13: la API no arranca (antes, solo fallaba la primera petición)...
    with pytest.raises(RuntimeError, match=motivo), TestClient(app):
        pass
    # ...y /health lo dice sin dar el detalle.
    salud = TestClient(app).get("/health").json()
    assert salud["runtime"] == "mal_configurado" and salud["status"] == "degradado"
    assert motivo not in json.dumps(salud)


def test_modo_real_no_arranca_con_camara(monkeypatch, tmp_path, limpiar):
    # BQ-2: en la simulación la cámara filmaría a los autores dentro de las sesiones P01-P20.
    _entorno_real(monkeypatch, tmp_path, INTEGRIDAD_CAMARA="1")
    with pytest.raises(HTTPException) as exc:
        get_runtime()
    assert exc.value.status_code == 503 and "INTEGRIDAD_CAMARA" in exc.value.detail
    with pytest.raises(RuntimeError, match="INTEGRIDAD_CAMARA"), TestClient(app):
        pass


def test_con_configuracion_valida_arranca_y_health_dice_ok(monkeypatch, tmp_path, limpiar):
    _entorno_real(monkeypatch, tmp_path)
    with TestClient(app) as client:
        salud = client.get("/health").json()
    assert salud["runtime"] == "ok" and salud["status"] == "ok"


# --- T2: bóveda cifrada -----------------------------------------------------------------------


def _sesion(sid: str, cv: str = DEMO_CV, secreto: bytes | None = SECRETO) -> LiveSession:
    s = LiveSession(sid, llm=FakeLLM(), models={"anonymizer": "f", "judge": "f", "assistant": "f"},
                    use_docker=False, use_ner=False, runs_dir=None, secreto=secreto)
    s.start(cv, declared=Demographics(gender="femenino", surname_origin="andino"))
    return s


def test_boveda_sqlite_cifrada_solo_se_lee_con_la_clave(tmp_path):
    def store(secreto):
        return SqliteStore(tmp_path / "sesiones.sqlite", tmp_path / "boveda.sqlite",
                           lambda: {"llm": FakeLLM(), "models": {}, "use_docker": False,
                                    "use_ner": False, "runs_dir": None}, secreto=secreto)

    sesion = _sesion("s-1")
    store(SECRETO).put(sesion)
    crudo = (tmp_path / "boveda.sqlite").read_bytes()
    for dato in (b"Quispe", b"femenino", b"andino"):
        assert dato not in crudo
    assert store(SECRETO).get("s-1").snapshot()[1] == sesion.snapshot()[1]
    with pytest.raises(SecretoFaltante):
        store(None).get("s-1")
    with pytest.raises(InvalidToken):  # otra clave: el token no se autentica
        store(OTRO).get("s-1")


def test_sesiones_sqlite_cifrada_con_secreto_y_filas_antiguas_en_claro_legibles(tmp_path):
    # F3-API-03 (M3): prompts, respuestas y código del candidato iban en claro en sesiones.sqlite.
    def store(secreto):
        return SqliteStore(tmp_path / "sesiones.sqlite", tmp_path / "boveda.sqlite",
                           lambda: {"llm": FakeLLM(), "models": {}, "use_docker": False,
                                    "use_ner": False, "runs_dir": None}, secreto=secreto)

    sesion = _sesion("s-1")
    sesion.save_code(sesion.state.artifact.final_code + "\n# Autora: Nayeli 45678912\n")
    store(SECRETO).put(sesion)
    crudo = (tmp_path / "sesiones.sqlite").read_bytes()
    for dato in (b"Nayeli", b"45678912", b'"session_id"'):
        assert dato not in crudo
    assert store(SECRETO).get("s-1").snapshot()[0] == sesion.snapshot()[0]
    with pytest.raises(SecretoFaltante, match="El almacén está cifrado"):
        store(None).get("s-1")
    # Fila escrita antes de F3-API-03 (bóveda cifrada, sesión en claro): al abrir el almacén con
    # secreto se cifra una vez y se sigue leyendo.
    claro = json.dumps(sesion.snapshot()[0], ensure_ascii=False)

    def poner_en_claro():
        with sqlite3.connect(tmp_path / "sesiones.sqlite") as db:
            db.execute("UPDATE sesiones SET datos = ? WHERE session_id = 's-1'", (claro,))
        db.close()

    poner_en_claro()
    abierto = store(SECRETO)
    assert b"Nayeli" not in (tmp_path / "sesiones.sqlite").read_bytes()
    assert abierto.get("s-1").snapshot()[0] == sesion.snapshot()[0]
    # Después de abrirlo, una fila en claro inyectada ya no se acepta (como en la bóveda).
    poner_en_claro()
    with pytest.raises(InvalidToken):
        abierto.get("s-1")


def test_sin_secreto_sesiones_sqlite_sigue_en_claro(tmp_path):
    store = SqliteStore(tmp_path / "sesiones.sqlite", tmp_path / "boveda.sqlite", dict, secreto=None)
    store.put(_sesion("s-1", secreto=None))
    with sqlite3.connect(tmp_path / "sesiones.sqlite") as db:
        assert db.execute("SELECT datos FROM sesiones").fetchone()[0].startswith("{")


def test_vault_json_cifrado_solo_se_lee_con_la_clave(tmp_path):
    anon = anonymizer.anonymize({"raw_cv": DEMO_CV, "session_id": "s-2"}, llm=FakeLLM(), model="f",
                                use_ner=False)
    state = SessionState(session_id="s-2", profile=anon.profile,
                         demographics=Demographics(gender="femenino"))
    _write_records(state, {}, HierarchicalWeights(), tmp_path, anon, use_ner=False, secreto=SECRETO)
    texto = (tmp_path / "vault" / "s-2.json").read_text(encoding="utf-8")
    assert "Quispe" not in texto and "femenino" not in texto
    assert json.loads(descifrar(SECRETO, texto))["demografia"]["gender"] == "femenino"
    with pytest.raises(SecretoFaltante):
        descifrar(None, texto)


def test_sin_secreto_la_boveda_sigue_en_claro_para_sinteticos(tmp_path):
    anon = anonymizer.anonymize({"raw_cv": DEMO_CV, "session_id": "s-3"}, llm=FakeLLM(), model="f",
                                use_ner=False)
    state = SessionState(session_id="s-3", profile=anon.profile)
    _write_records(state, {}, HierarchicalWeights(), tmp_path, anon, use_ner=False)
    assert "Quispe" in (tmp_path / "vault" / "s-3.json").read_text(encoding="utf-8")


# --- T3: HMAC en hash_valor y hash_cv ---------------------------------------------------------


def _sha(texto: str) -> str:
    return hashlib.sha256(texto.encode("utf-8")).hexdigest()


def test_hashes_con_hmac_estables_con_la_clave_y_no_reproducibles_sin_ella():
    a = desesgar(DEMO_CV, llm_determinista, use_ner=False, clave_hash=SECRETO)
    b = desesgar(DEMO_CV, llm_determinista, use_ner=False, clave_hash=SECRETO)
    c = desesgar(DEMO_CV, llm_determinista, use_ner=False, clave_hash=OTRO)
    assert a.registro.hash_cv == b.registro.hash_cv
    assert [e.hash_valor for e in a.registro.eliminados] == [e.hash_valor for e in b.registro.eliminados]
    assert a.registro.hash_cv not in (_sha(DEMO_CV), c.registro.hash_cv)
    sin_sal = {_sha(original) for _, original in a.boveda}
    assert a.registro.eliminados and not sin_sal & {e.hash_valor for e in a.registro.eliminados}


def test_sin_clave_se_mantiene_sha256_para_sinteticos():
    r = desesgar(DEMO_CV, llm_determinista, use_ner=False)
    assert r.registro.hash_cv == _sha(DEMO_CV)


def test_la_sesion_en_vivo_usa_hmac_con_su_secreto():
    record = _sesion("s-4").snapshot()[0]["desesgador"]
    assert record["hash_cv"] != _sha(DEMO_CV)
    assert record["modelo"] == "f"


# --- T4: purga con acta -----------------------------------------------------------------------


LOG, CACHE = "registro_llm.jsonl", "cache_llm"  # nombres no por defecto: se leen de Settings


@pytest.fixture
def runs(tmp_path, monkeypatch):
    """runs/ temporal con dos sesiones; LLM_LOG_PATH y LLM_CACHE_DIR apuntan dentro de él."""
    monkeypatch.chdir(tmp_path)  # sin el .env del repo: nunca se toca runs/ real
    runs = tmp_path / "runs"
    monkeypatch.setenv("LLM_LOG_PATH", str(runs / LOG))
    monkeypatch.setenv("LLM_CACHE_DIR", str(runs / CACHE))
    store = SqliteStore(runs / "sesiones.sqlite", runs / "boveda.sqlite", dict, secreto=None)
    for sid, cv in (("sesA", DEMO_CV), ("sesB", OTRO_CV)):
        s = _sesion(sid, cv, secreto=None)
        store.put(s)
        _write_records(s.state, {}, HierarchicalWeights(), runs, s._anon, use_ner=False)
    (runs / CACHE).mkdir()
    lineas = []
    for sid, h in (("sesA", "a" * 64), ("sesA", "c" * 64), ("sesB", "b" * 64), (None, "d" * 64)):
        lineas.append(json.dumps({"role": "judge", "session_id": sid, "request_hash": h}))
        (runs / CACHE / f"{h}.json").write_text(json.dumps({"text": f"resp {sid}"}), encoding="utf-8")
    (runs / LOG).write_text("\n".join(lineas) + "\n", encoding="utf-8")
    return runs


def _ids(runs):
    with sqlite3.connect(runs / "sesiones.sqlite") as db:
        return [r[0] for r in db.execute("SELECT session_id FROM sesiones")]


def test_purga_de_un_participante_borra_todo_lo_suyo_y_deja_acta(runs, tmp_path):
    from nomos.purga import main

    acta = tmp_path / "actas" / "acta.json"
    assert main(["--runs", str(runs), "--sesion", "sesA", "--acta", str(acta)]) == 0

    assert _ids(runs) == ["sesB"]
    for archivo in ("sesiones.sqlite", "boveda.sqlite"):
        assert b"Quispe" not in (runs / archivo).read_bytes()  # VACUUM: sin restos en páginas libres
    assert b"Flores" in (runs / "boveda.sqlite").read_bytes()
    assert not (runs / "vault" / "sesA.json").exists() and not (runs / "sessions" / "sesA.json").exists()
    assert (runs / "vault" / "sesB.json").exists() and (runs / "sessions" / "sesB.json").exists()
    log = (runs / LOG).read_text(encoding="utf-8")
    assert "sesA" not in log and "sesB" in log
    assert sorted(p.stem[0] for p in (runs / CACHE).iterdir()) == ["b", "d"]

    texto = acta.read_text(encoding="utf-8")
    datos = json.loads(texto)
    assert datos["alcance"] == "participante" and datos["verificado"] is True
    assert datos["fecha"].endswith("-05:00")  # hora de Perú
    assert len(datos["borrado"]) == 8  # 2 filas, 2 JSON, 2 líneas del log, 2 de caché
    assert all(len(item["sha256"]) == 64 for item in datos["borrado"])
    for dato in ("sesA", "Quispe", "maria.quispe", "a" * 64):
        assert dato not in texto


def test_purga_total_borra_todas_las_sesiones(runs, tmp_path):
    from nomos.purga import main

    acta = tmp_path / "acta_total.json"
    assert main(["--runs", str(runs), "--todo", "--acta", str(acta)]) == 0

    assert not (runs / "sesiones.sqlite").exists() and not (runs / "boveda.sqlite").exists()
    assert not list((runs / "vault").glob("*.json")) and not list((runs / "sessions").glob("*.json"))
    assert [json.loads(x)["session_id"] for x in
            (runs / LOG).read_text(encoding="utf-8").splitlines()] == [None]
    assert [p.stem[0] for p in (runs / CACHE).iterdir()] == ["d"]
    datos = json.loads(acta.read_text(encoding="utf-8"))
    assert datos["alcance"] == "total" and datos["verificado"] is True and len(datos["sesiones"]) == 2


@pytest.mark.parametrize("sid", ["../fuera", "a/b", ""])
def test_purga_rechaza_ids_que_no_son_de_sesion(runs, tmp_path, sid):
    from nomos.purga import main

    with pytest.raises(SystemExit):
        main(["--runs", str(runs), "--sesion", sid, "--acta", str(tmp_path / "a.json")])
    assert sorted(_ids(runs)) == ["sesA", "sesB"]


@pytest.mark.parametrize("variable", ["LLM_LOG_PATH", "LLM_CACHE_DIR"])
def test_purga_aborta_si_el_registro_o_la_cache_estan_fuera_de_runs(runs, tmp_path, monkeypatch, variable):
    from nomos.purga import main

    monkeypatch.setenv(variable, str(tmp_path / "otro_lugar"))
    with pytest.raises(SystemExit):
        main(["--runs", str(runs), "--sesion", "sesA", "--acta", str(tmp_path / "a.json")])
    assert sorted(_ids(runs)) == ["sesA", "sesB"] and not (tmp_path / "a.json").exists()


def test_purga_de_una_sesion_inexistente_falla_sin_acta(runs, tmp_path):
    from nomos.purga import main

    acta = tmp_path / "a.json"
    assert main(["--runs", str(runs), "--sesion", "noExiste", "--acta", str(acta)]) != 0
    assert not acta.exists()
    assert sorted(_ids(runs)) == ["sesA", "sesB"]
