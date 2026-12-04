"""Modo "API viva" (EJ-001 v4): lo que no dice la documentación debe poder descubrirse explorando.

Justicia: cada comportamiento que evalúa un test oculto se observa con una exploración
determinista de la API de pruebas. Si no se pudiera observar, el test castigaría adivinar.
"""

import importlib.util
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from nomos.config import EXERCISES_DIR
from nomos.exercises.explorar import explorar
from nomos.exercises.live_api import cliente, hidden_api_file, load_hidden_api
from nomos.sandbox.runner import run_tests
from nomos.validation.one_shot import build_messages

EJ = EXERCISES_DIR / "EJ-001"


def _pagina(api, cursor=None):
    params = {"limit": 100} | ({"cursor": cursor} if cursor else {})
    resp = api.get("/orders", params=params)
    while resp.status_code == 429:  # el candidato explorando simplemente vuelve a pedir
        resp = api.get("/orders", params=params)
    return resp.json()


def _explorar_todo():
    api = cliente("EJ-001")
    pedidos, cursor = [], None
    while True:
        body = _pagina(api, cursor)
        pedidos += body["data"]
        cursor = body["next_cursor"]
        if cursor is None:
            return pedidos


def _dt(value):
    return datetime.fromisoformat(value)


def test_se_observa_una_fecha_sin_offset_y_su_equivalente_en_hora_de_lima():
    # PF-006: el mismo pedido reaparece con la misma hora de pared y offset -05:00.
    versiones = [p for p in _explorar_todo() if p["id"] == "o-0912"]
    sin_offset = [v for v in versiones if _dt(v["created_at"]).tzinfo is None]
    con_offset = [v for v in versiones if _dt(v["created_at"]).tzinfo is not None]
    assert sin_offset and con_offset
    assert con_offset[0]["created_at"] == sin_offset[0]["created_at"] + "-05:00"


def test_se_observa_un_total_que_no_es_texto():
    # PF-007
    assert any(not isinstance(p["total"], str) for p in _explorar_todo())


def test_se_observa_un_429_con_retry_after_como_fecha_http():
    # PF-009: la primera petición de la página 2 responde 429 con fecha HTTP y Date.
    api = cliente("EJ-001")
    _pagina(api)
    resp = api.get("/orders", params={"limit": 100, "cursor": "c2"})
    assert resp.status_code == 429
    assert not resp.headers["Retry-After"].isdigit() and "Date" in resp.headers
    assert api.get("/orders", params={"limit": 100, "cursor": "c2"}).status_code == 200


def test_se_observan_duplicados_cuyo_orden_como_texto_engana():
    # PF-003 y PF-005: el mismo id aparece dos veces; comparar updated_at como texto da la
    # versión equivocada.
    versiones = [p for p in _explorar_todo() if p["id"] == "o-4480"]
    assert len(versiones) == 2
    por_texto = max(versiones, key=lambda v: v["updated_at"])
    por_instante = max(versiones, key=lambda v: _dt(v["updated_at"]))
    assert por_texto is not por_instante


def test_se_observa_un_pedido_cancelado_en_su_version_mas_reciente():
    versiones = [p for p in _explorar_todo() if p["id"] == "o-4472"]
    assert max(versiones, key=lambda v: _dt(v["updated_at"]))["status"] == "cancelled"


def test_la_referencia_funciona_contra_la_api_de_pruebas():
    spec = importlib.util.spec_from_file_location("_referencia_ej001", EJ / "reference_solution.py")
    referencia = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(referencia)  # código propio
    esperado = load_hidden_api("EJ-001").ESPERADO
    result = referencia.fetch_all_orders(cliente("EJ-001"), sleep=lambda s: None)
    assert [{**o, "created_at": o["created_at"].isoformat()} for o in result] == esperado
    assert all(o["created_at"].tzinfo == UTC for o in result)


def test_la_referencia_pasa_todo_y_el_codigo_inicial_nada():
    ref = (EJ / "reference_solution.py").read_text(encoding="utf-8")
    report = run_tests(ref, EJ, use_docker=False)  # solo con código propio
    assert report.by_suite["hidden"] == (16, 16)
    starter = (EJ / "starter.py").read_text(encoding="utf-8")
    assert run_tests(starter, EJ, use_docker=False).passed == 0


def test_la_api_oculta_nunca_entra_al_prompt():
    content = build_messages(EJ)[1]["content"]
    codigo_oculto = (EJ / "hidden_api.py").read_text(encoding="utf-8")
    assert "class LiveAPI" not in content
    # Ningún dato de la API de pruebas aparece en el prompt.
    for linea in codigo_oculto.splitlines():
        if '"id": "o-' in linea:
            pedido = linea.split('"id": "')[1].split('"')[0]
            if pedido not in ("o-4471", "o-4472"):  # estos dos sí están en la documentación
                assert pedido not in content, pedido


def test_build_messages_rechaza_la_api_oculta(tmp_path):
    meta = json.loads((EJ / "exercise.json").read_text(encoding="utf-8"))
    for name in ("enunciado.md", "starter.py", "test_public.py", "hidden_api.py"):
        (tmp_path / name).write_text((EJ / name).read_text(encoding="utf-8"), encoding="utf-8")
    (tmp_path / "fakes.py").write_text("# fakes\n", encoding="utf-8")
    meta["codigo_inicial"] = "hidden_api.py"  # un ejercicio mal configurado
    (tmp_path / "exercise.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="API oculta"):
        build_messages(tmp_path)


def test_solo_los_ejercicios_de_api_viva_declaran_api_oculta():
    assert hidden_api_file(EJ) == "hidden_api.py"
    assert hidden_api_file(EXERCISES_DIR / "EJ-002") is None
    with pytest.raises(ValueError):
        cliente("EJ-002")


def test_la_cli_de_exploracion_muestra_status_headers_y_cuerpo():
    salida = explorar("EJ-001", ["/orders?limit=100", "/orders?limit=100&cursor=c2", "/orders?limit=100&cursor=c2"])
    assert salida.count("status: 200") == 2 and salida.count("status: 429") == 1
    assert "Retry-After: Wed, 04 Mar 2026 14:31:05 GMT" in salida
    assert '"o-0912"' in salida


def test_cada_sesion_de_exploracion_arranca_igual():
    assert explorar("EJ-001", ["/orders?limit=100&cursor=c2"]) == explorar(
        "EJ-001", ["/orders?limit=100&cursor=c2"]
    )


def test_la_api_oculta_no_es_un_archivo_de_soporte_publico():
    from nomos.sandbox.runner import SUPPORT_FILES

    assert "hidden_api.py" not in SUPPORT_FILES
    assert Path(EJ / "hidden_api.py").exists()
