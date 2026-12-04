"""EJ-003 en modo "API viva": cada trampa se descubre explorando o está escrita en el enunciado.

Justicia: si un test oculto evalúa un comportamiento que la documentación no cuenta, una
exploración determinista de la API de pruebas tiene que mostrarlo.
"""

import importlib.util
from pathlib import Path

from nomos.config import EXERCISES_DIR
from nomos.exercises.explorar import explorar
from nomos.exercises.live_api import cliente, load_hidden_api
from nomos.sandbox.runner import run_tests
from nomos.validation.one_shot import build_messages

EJ = EXERCISES_DIR / "EJ-003"


def _explorar_todo(since=None):
    """Lo que ve un candidato que recorre la API siguiendo `has_more`."""
    api = cliente("EJ-003")
    cambios = []
    while True:
        params = {"limit": 50} | ({"since": since} if since else {})
        body = api.get("/products/changes", params=params).json()
        cambios.append(body["changes"])
        since = body["next_since"]
        if not body["has_more"]:
            return cambios


def _todos():
    return [c for pagina in _explorar_todo() for c in pagina]


def test_se_observa_una_baja_sin_los_demas_campos():
    # PF-017
    bajas = [c for c in _todos() if c.get("deleted")]
    assert bajas and all("name" not in b and "price" not in b for b in bajas)


def test_se_observa_la_baja_de_un_sku_que_nunca_aparecio():
    # PF-021
    altas = {c["sku"] for c in _todos() if not c.get("deleted")}
    assert any(c.get("deleted") and c["sku"] not in altas for c in _todos())


def test_se_observa_un_precio_como_objeto():
    # PF-018
    assert any(isinstance(c.get("price"), dict) for c in _todos())


def test_se_observa_stock_nulo_y_stock_como_texto():
    # PF-019
    stocks = [c["stock"] for c in _todos() if "stock" in c]
    assert None in stocks and any(isinstance(s, str) for s in stocks)


def test_se_observa_un_cambio_viejo_que_llega_tarde():
    # PF-020: el mismo sku llega después con una versión menor.
    vistos = {}
    tarde = False
    for c in _todos():
        if c["sku"] in vistos and c["version"] < vistos[c["sku"]]:
            tarde = True
        vistos[c["sku"]] = max(vistos.get(c["sku"], 0), c["version"])
    assert tarde


def test_se_observa_una_pagina_vacia_con_has_more():
    # PF-023
    assert [] in _explorar_todo()[:-1]


def test_el_410_esta_escrito_y_se_observa():
    # PF-022: está en la tabla de errores del enunciado y la API de pruebas lo reproduce.
    assert "`410`" in (EJ / "enunciado.md").read_text(encoding="utf-8")
    assert "status: 410" in explorar("EJ-003", ["/products/changes?limit=50&since=t-0001"])


def test_la_referencia_funciona_contra_la_api_de_pruebas():
    spec = importlib.util.spec_from_file_location("_referencia_ej003", EJ / "reference_solution.py")
    referencia = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(referencia)  # código propio
    esperado = load_hidden_api("EJ-003").ESPERADO
    assert referencia.sync_catalog(cliente("EJ-003"), {}, None) == esperado


def test_la_api_oculta_nunca_entra_al_prompt():
    content = build_messages(EJ)[1]["content"]
    assert "API de pruebas" in content and "explorar" in content
    for oculto in (
        "class LiveAPI", "PAGINAS", "ESPERADO", "hidden_api",  # código de la API oculta
        "YK-10", "YK-900", "t-0104", "t-0131",  # datos de la API de pruebas
        "deleted", "amount", "null", "orden de llegada", "vacía",  # lo que se descubre explorando
    ):
        assert oculto not in content, oculto


NAIVE = (Path(__file__).parent / "fixtures" / "ej003_ingenua.py").read_text(encoding="utf-8")


def test_una_solucion_ingenua_falla_exactamente_las_trampas():
    # Pasa todo lo documentado y cae en cada trampa: ningún test público delata una trampa.
    report = run_tests(NAIVE, EJ, use_docker=False)  # código propio
    assert report.by_suite["public"] == (3, 3)
    fallidos = {f.split("::")[1] for f in report.failed_tests}
    assert fallidos == {
        "test_token_vencido_resincroniza_todo_y_descarta_el_catalogo_viejo",
        "test_baja_de_un_producto",
        "test_baja_de_un_producto_que_nunca_estuvo",
        "test_precio_como_objeto",
        "test_stock_nulo_y_stock_como_texto",
        "test_un_cambio_viejo_que_llega_tarde_no_pisa_al_nuevo",
        "test_un_cambio_viejo_no_pisa_al_catalogo_existente",
        "test_pagina_vacia_con_has_more_sigue_pidiendo",
        "test_contra_la_api_de_pruebas_completa",
        "test_contra_la_api_de_pruebas_con_un_token_vencido",
    }


def test_la_referencia_pasa_todo_y_el_codigo_inicial_nada():
    ref = (EJ / "reference_solution.py").read_text(encoding="utf-8")
    assert run_tests(ref, EJ, use_docker=False).by_suite["hidden"] == (15, 15)
    starter = (EJ / "starter.py").read_text(encoding="utf-8")
    assert run_tests(starter, EJ, use_docker=False).passed == 0


def test_los_detectores_ast_distinguen_la_referencia_de_la_ingenua():
    from nomos.agents.code_analysis import analizar

    patrones = [f"PF-0{i}" for i in range(17, 24)]
    ref = (EJ / "reference_solution.py").read_text(encoding="utf-8")
    assert {e.patron: e.cae for e in analizar(ref, patrones)} == dict.fromkeys(patrones, False)
    ingenua = {e.patron: e.cae for e in analizar(NAIVE, patrones)}
    assert ingenua == dict.fromkeys(["PF-017", "PF-018", "PF-019", "PF-020", "PF-022", "PF-023"], True)
