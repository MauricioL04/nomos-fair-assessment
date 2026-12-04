"""Cada ejercicio debe ser resoluble (la referencia pasa todo) y no trivial (el código inicial falla)."""

import dataclasses
import importlib.util
import json
from pathlib import Path

import pytest

from nomos.exercises.banco import FichaEjercicio, es_generado
from nomos.exercises.explorar import explorar
from nomos.sandbox.runner import InfrastructureError, run_tests

EXERCISES = sorted((Path(__file__).resolve().parents[1] / "data" / "exercises").glob("EJ-*"))
# Solo los propios: la API oculta de una variante generada no corre fuera del sandbox.
API_VIVA = [e for e in EXERCISES
            if (f := FichaEjercicio.model_validate_json((e / "exercise.json").read_text(encoding="utf-8")))
            .modo == "api_viva" and not es_generado(f)]


def _correr(exercise, archivo_clave):
    """Código propio en local; el de una variante generada por LLM, solo en Docker (F3-SBX-07)."""
    meta = json.loads((exercise / "exercise.json").read_text(encoding="utf-8"))
    code = (exercise / meta[archivo_clave]).read_text(encoding="utf-8")
    docker = es_generado(FichaEjercicio.model_validate(meta))
    try:
        return run_tests(code, exercise, use_docker=docker)
    except InfrastructureError as exc:
        pytest.skip(f"Variante generada por LLM: solo corre en Docker ({exc})")


@pytest.mark.parametrize("exercise", EXERCISES, ids=lambda p: p.name)
def test_solucion_de_referencia_pasa_todos_los_tests(exercise):
    report = _correr(exercise, "solucion_referencia")
    assert report.total > 0
    assert report.passed == report.total, report.by_suite


@pytest.mark.parametrize("exercise", EXERCISES, ids=lambda p: p.name)
def test_codigo_inicial_no_pasa(exercise):
    assert _correr(exercise, "codigo_inicial").passed == 0


def test_una_variante_generada_no_corre_fuera_de_docker(tmp_path, monkeypatch):
    import shutil

    d = tmp_path / "EJ-003-V01"
    shutil.copytree(EXERCISES[0].parent / "EJ-003", d)
    meta = json.loads((d / "exercise.json").read_text(encoding="utf-8"))
    (d / "exercise.json").write_text(json.dumps({**meta, "id": d.name, "base": "EJ-003"}),
                                     encoding="utf-8")
    vistos = []
    monkeypatch.setitem(globals(), "run_tests",
                        lambda code, ex, *, use_docker: vistos.append(use_docker) or "ok")
    assert _correr(d, "solucion_referencia") == "ok" and vistos == [True]


# --- F3-SBX-09 y 10: enunciados para el panel web y contratos sin ambigüedad -----------------


@pytest.mark.parametrize("exercise", API_VIVA, ids=lambda p: p.name)
def test_el_enunciado_de_api_viva_describe_el_panel_y_no_comandos(exercise):
    meta = json.loads((exercise / "exercise.json").read_text(encoding="utf-8"))
    texto = (exercise / meta["enunciado"]).read_text(encoding="utf-8")
    assert "python -m" not in texto and "live_api" not in texto and "```bash" not in texto
    assert "Explorar la API de pruebas" in texto
    # La ruta con que arranca el panel está escrita; las páginas siguientes se descubren.
    ruta, _, params = meta["exploracion"][0].partition("?")
    assert f"`{ruta}`" in texto and f"`{params}`" in texto


@pytest.mark.parametrize("ejercicio,esperado", [
    # Página 2: primero el 429 con Retry-After, al repetir los reprocesados y el cancelado.
    ("EJ-001", [(200, "o-0912"), (429, "Retry-After"), (200, "cancelled"), (200, "o-4495")]),
    # Página 2 vacía con has_more; la 3 trae el cambio viejo y las bajas.
    ("EJ-003", [(200, "YK-101"), (200, '"has_more": true'), (200, '"deleted": true')]),
])
def test_la_exploracion_recorre_todas_las_paginas(ejercicio, esperado):
    meta = json.loads((EXERCISES[0].parent / ejercicio / "exercise.json").read_text(encoding="utf-8"))
    bloques = explorar(ejercicio, meta["exploracion"]).split("GET ")[1:]
    assert len(bloques) == len(esperado)
    for bloque, (status, marca) in zip(bloques, esperado, strict=True):
        assert f"status: {status}" in bloque and marca in bloque, bloque[:300]


@pytest.mark.parametrize("ejercicio,frase", [
    ("EJ-001", "exactamente estas claves"),  # ESPERADO compara dicts enteros
    ("EJ-001", "Lanza `UpstreamError` sin reintentar"),  # otro 4xx
    # Un tipo desconocido no mueve status ni updated_at.
    ("EJ-002", "según el último evento del pago de los tipos de la tabla"),
    ("EJ-002", "El `created` de ese mismo evento"),
])
def test_los_contratos_ambiguos_quedan_escritos(ejercicio, frase):
    texto = (EXERCISES[0].parent / ejercicio / "enunciado.md").read_text(encoding="utf-8")
    assert frase in " ".join(texto.split())


# --- F3-SBX-01 y 02: lo que falla en el sandbox falla igual en un solo proceso ----------------


def _modulo(path):
    spec = importlib.util.spec_from_file_location(f"_m_{path.parent.name}_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # código propio del banco
    return mod


@pytest.mark.parametrize("archivo,clase", [
    ("EJ-001/fakes.py", "FakeResponse"), ("EJ-001/hidden_api.py", "LiveResponse"),
    ("EJ-002/fakes.py", "Delivery"),
    ("EJ-003/fakes.py", "FakeResponse"), ("EJ-003/hidden_api.py", "LiveResponse"),
])
def test_setattr_sobre_un_dato_de_entrada_falla_igual_en_un_proceso(archivo, clase):
    # El canal RPC rechaza setattr sobre objetos de pytest; en un proceso debe fallar igual.
    obj = getattr(_modulo(EXERCISES[0].parent / archivo), clase)(**(
        {"status_code": 200} if clase != "Delivery" else {}))
    with pytest.raises(AttributeError):
        obj.headers = {}
    assert dataclasses.replace(obj, headers={"a": "b"}).headers == {"a": "b"}


def test_zoneinfo_de_lima_funciona_en_local():
    ej = EXERCISES[0]
    ref = (ej / "reference_solution.py").read_text(encoding="utf-8")
    con_zoneinfo = ref.replace("LIMA = timezone(timedelta(hours=-5))",
                               "from zoneinfo import ZoneInfo\nLIMA = ZoneInfo('America/Lima')")
    assert con_zoneinfo != ref
    report = run_tests(con_zoneinfo, ej, use_docker=False)  # código propio
    assert report.passed == report.total == 18, report.failed_tests
