"""Banco de ejercicios: `exercise.json` es la única fuente de verdad del estado (spec, sección 4)."""

import json
import shutil

import pytest

from nomos.config import EXERCISES_DIR
from nomos.exercises.banco import (
    FichaEjercicio,
    cargar_banco,
    elegibles,
    huella_archivos,
    motivos_no_elegible,
    version_banco,
)
from nomos.graph.loader import read_nodes, read_relationships
from nomos.validation.one_shot import Attempt, ValidationResult, save


def test_las_tres_bases_cargan_y_ninguna_es_elegible_hoy():
    fichas = cargar_banco()
    assert {"EJ-001", "EJ-002", "EJ-003"} <= set(fichas)
    assert elegibles() == {}


def test_todo_validado_del_repo_es_elegible():
    for id_, ficha in cargar_banco().items():
        if ficha.estado == "validado":
            assert motivos_no_elegible(EXERCISES_DIR / id_, ficha) == [], id_


def test_ej001_v4_no_es_elegible_con_la_validacion_de_v2():
    ficha = cargar_banco()["EJ-001"]
    assert ficha.estado == "borrador"
    assert motivos_no_elegible(EXERCISES_DIR / "EJ-001", ficha)


def test_un_ejercicio_validado_completo_es_elegible(banco_falso):
    d = banco_falso("EJ-100", "medio", ["api"])
    assert set(elegibles(d.parent)) == {"EJ-100"}


def test_una_validacion_de_otra_version_no_es_elegible(banco_falso):
    d = banco_falso("EJ-101", "medio", ["api"])
    (d / "enunciado.md").write_text("otro enunciado", encoding="utf-8")
    ficha = cargar_banco(d.parent)["EJ-101"]
    assert any("huella" in m for m in motivos_no_elegible(d, ficha))


def test_la_huella_no_depende_del_fin_de_linea(banco_falso):
    # En Windows (autocrlf) los archivos tienen CRLF y en un clon de Linux, LF.
    d = banco_falso("EJ-104", "medio", ["api"])
    ficha = cargar_banco(d.parent)["EJ-104"]
    ruta = d / "enunciado.md"
    ruta.write_bytes(b"linea 1\nlinea 2\n")
    antes = huella_archivos(d, ficha)
    ruta.write_bytes(b"linea 1\r\nlinea 2\r\n")
    assert huella_archivos(d, ficha) == antes


def test_tasa_fuera_de_la_banda_del_nivel_no_es_elegible(banco_falso):
    d = banco_falso("EJ-102", "alto", ["api"], tasa=0.35)
    assert "EJ-102" not in elegibles(d.parent)


def test_sin_revision_humana_no_es_elegible(banco_falso):
    d = banco_falso("EJ-105", "bajo", ["api"])
    meta = json.loads((d / "exercise.json").read_text(encoding="utf-8"))
    meta["revision_humana"]["aprobado"] = False
    (d / "exercise.json").write_text(json.dumps(meta), encoding="utf-8")
    assert elegibles(d.parent) == {}


def test_ficha_invalida_falla_con_el_id(banco_falso):
    d = banco_falso("EJ-103", "medio", ["api"])
    meta = json.loads((d / "exercise.json").read_text(encoding="utf-8"))
    meta["nivel"] = "experto"
    (d / "exercise.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="EJ-103"):
        cargar_banco(d.parent)


def test_version_banco_depende_solo_de_ids_y_niveles(banco_falso):
    banco_falso("EJ-106", "bajo", ["api"])
    d = banco_falso("EJ-107", "alto", ["http"])
    v = version_banco(cargar_banco(d.parent))
    (d / "enunciado.md").write_text("otro", encoding="utf-8")
    assert version_banco(cargar_banco(d.parent)) == v
    assert len(v) == 64


def _aristas(tipo: str) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for r in read_relationships():
        if r["type"] == tipo:
            out.setdefault(r["from_id"], set()).add(r["to_id"])
    return out


def test_conceptos_y_trampas_coinciden_con_el_grafo():
    requiere, trampas = _aristas("REQUIERE"), _aristas("TIENE_TRAMPA")
    for id_, ficha in cargar_banco().items():
        assert set(ficha.conceptos) == requiere.get(id_, set()), id_
        assert set(ficha.trampas_ia) == trampas.get(id_, set()), id_


def test_ejercicio_csv_coincide_con_las_fichas():
    fichas = cargar_banco()
    filas = read_nodes()["Ejercicio"]
    assert {f["id"] for f in filas} == set(fichas)
    for fila in filas:
        ficha = fichas[fila["id"]]
        esperado = {
            "id": ficha.id, "titulo": ficha.titulo, "perfil": ficha.perfil,
            "nivel": ficha.nivel, "base": ficha.base or "",
        }
        assert fila == esperado


def test_save_de_one_shot_guarda_la_huella(tmp_path, monkeypatch):
    d = tmp_path / "EJ-002"
    shutil.copytree(EXERCISES_DIR / "EJ-002", d, ignore=shutil.ignore_patterns("__pycache__"))
    monkeypatch.chdir(tmp_path)
    intento = Attempt(
        model="falso", sample=0, hidden_passed=1, hidden_total=2, public_passed=1, public_total=1
    )
    huella = huella_archivos(d, cargar_banco(tmp_path)["EJ-002"])
    save(ValidationResult("EJ-002", 0.30, 0.7, [intento], huella), d)
    ficha = FichaEjercicio.model_validate_json((d / "exercise.json").read_text(encoding="utf-8"))
    assert ficha.validacion_one_shot["huella_archivos"] == huella_archivos(d, ficha)
    assert ficha.estado == "borrador"  # validar no cambia el estado: falta la revisión humana


def test_en_api_viva_solo_cuenta_la_validacion_con_exploracion(banco_falso):
    # Decisión del equipo (F3-SBX-03): en api_viva manda la tasa medida CON la exploración.
    d = banco_falso("EJ-109", "medio", ["api"])
    meta = json.loads((d / "exercise.json").read_text(encoding="utf-8"))
    meta.update(modo="api_viva", api_oculta="fakes.py", exploracion=["/x?limit=1"])
    meta["validacion_one_shot"]["huella_archivos"] = huella_archivos(
        d, FichaEjercicio.model_validate(meta))
    ficha = FichaEjercicio.model_validate(meta)
    assert "validación de api_viva sin exploración" in motivos_no_elegible(d, ficha)
    meta["validacion_one_shot"].update(con_exploracion=True, exploracion=["/x?limit=1"])
    assert motivos_no_elegible(d, FichaEjercicio.model_validate(meta)) == []


def test_la_exploracion_validada_debe_ser_la_actual(banco_falso):
    # Revisor (8): la tasa con exploración vale para esas páginas; si cambian, no es elegible.
    d = banco_falso("EJ-111", "medio", ["api"])
    meta = json.loads((d / "exercise.json").read_text(encoding="utf-8"))
    meta.update(modo="api_viva", api_oculta="fakes.py", exploracion=["/x?limit=1"])
    antes = huella_archivos(d, FichaEjercicio.model_validate(meta))
    meta["validacion_one_shot"].update(huella_archivos=antes, con_exploracion=True,
                                       exploracion=["/x?limit=1"])
    meta["exploracion"] = ["/x?limit=1", "/x?limit=1&cursor=2"]
    ficha = FichaEjercicio.model_validate(meta)
    assert huella_archivos(d, ficha) != antes  # la exploración entra en la huella
    motivos = motivos_no_elegible(d, ficha)
    assert "la exploración validada no es la actual" in motivos
    assert "la huella de archivos no coincide con la validada" in motivos


def test_una_variante_queda_marcada_como_generada(banco_falso):
    from nomos.exercises.banco import es_generado

    d = banco_falso("EJ-110", "medio", ["api"], elegible=False)
    ficha = cargar_banco(d.parent)["EJ-110"]
    assert not es_generado(ficha)
    assert es_generado(ficha.model_copy(update={"base": "EJ-001"}))
    assert es_generado(ficha.model_copy(update={"modelo_generador": "anthropic/claude-sonnet-5.5"}))


@pytest.mark.parametrize("estado", ["borrador", "rechazado", "retirado"])
def test_un_no_validado_no_lee_archivos_para_la_huella(banco_falso, estado, monkeypatch):
    from nomos.exercises import banco

    d = banco_falso("EJ-108", "medio", ["api"], elegible=False)
    ficha = cargar_banco(d.parent)["EJ-108"].model_copy(update={"estado": estado})
    (d / "enunciado.md").unlink()

    def no_leer(*args):
        raise AssertionError("No debe calcular la huella")

    monkeypatch.setattr(banco, "huella_archivos", no_leer)
    assert f"estado {estado}" in motivos_no_elegible(d, ficha)


def test_un_validado_con_archivo_faltante_devuelve_el_error_como_motivo(banco_falso):
    d = banco_falso("EJ-109", "medio", ["api"])
    (d / "enunciado.md").unlink()
    ficha = cargar_banco(d.parent)["EJ-109"]
    motivos = motivos_no_elegible(d, ficha)
    assert any("huella" in m and "enunciado.md" in m for m in motivos)
    assert elegibles(d.parent) == {}
