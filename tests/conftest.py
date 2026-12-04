"""Fixtures compartidas."""

import json
from pathlib import Path

import pytest

from nomos.exercises.banco import BANDA_TASA, FichaEjercicio, huella_archivos

ARCHIVOS = {
    "enunciado": "enunciado.md",
    "codigo_inicial": "starter.py",
    "tests_publicos": "test_public.py",
    "tests_ocultos": "test_hidden.py",
    "solucion_referencia": "reference_solution.py",
}


@pytest.fixture
def banco_falso(tmp_path):
    """Crea ejercicios de prueba en `tmp_path/exercises`. Con `elegible`, la ficha queda validada
    con la huella de sus archivos y la tasa en la banda de su nivel (o la que se pase)."""

    def crear(
        id_: str, nivel: str, terminos: list[str], *, elegible: bool = True,
        tasa: float | None = None,
    ) -> Path:
        d = tmp_path / "exercises" / id_
        d.mkdir(parents=True)
        for nombre in [*ARCHIVOS.values(), "fakes.py"]:
            (d / nombre).write_text(f"# {id_} {nombre}\n", encoding="utf-8")
        meta = {
            "id": id_, "titulo": f"Ejercicio {id_}", "perfil": "backend-apis",
            **ARCHIVOS, "entry_point": "main", "modo": "clasico", "nivel": nivel, "base": None,
            "conceptos": [], "trampas_ia": [], "terminos": terminos, "duracion_min": 90,
            "estado": "borrador", "validacion_one_shot": None,
        }
        if elegible:
            bajo, alto = BANDA_TASA[nivel]
            meta["estado"] = "validado"
            meta["revision_humana"] = {"revisor": "test", "fecha": "2026-10-20", "aprobado": True}
            meta["validacion_one_shot"] = {
                "aceptado": True,
                "tasa_media_fallo_ocultos": (bajo + alto) / 2 if tasa is None else tasa,
                "huella_archivos": huella_archivos(d, FichaEjercicio.model_validate(meta)),
            }
        (d / "exercise.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        return d

    return crear
