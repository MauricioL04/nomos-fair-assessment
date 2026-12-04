"""Banco de ejercicios: la ficha de cada uno (`exercise.json`) es la única fuente de verdad.

Un ejercicio es elegible para A2 solo si está `validado`, su validación anti one-shot fue
aceptada sobre los archivos actuales (huella), tiene revisión humana aprobada y su tasa media
de fallo cae en la banda de su nivel. Ver la spec del planificador, sección 4.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from nomos.config import EXERCISES_DIR

Nivel = Literal["bajo", "medio", "alto"]
NIVELES: tuple[Nivel, ...] = ("bajo", "medio", "alto")

# Provisional (D4): banda de la tasa media de fallo one-shot por nivel. Cerrada abajo y
# abierta arriba, salvo "alto", que llega a 1.00 inclusive.
BANDA_TASA: dict[Nivel, tuple[float, float]] = {
    "bajo": (0.30, 0.45),
    "medio": (0.45, 0.60),
    "alto": (0.60, 1.00),
}


class RevisionHumana(BaseModel):
    revisor: str
    fecha: date
    aprobado: bool
    nota: str = ""


class FichaEjercicio(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str = Field(pattern=r"^EJ-\d{3}(-V\d{2})?$")
    titulo: str
    perfil: str
    enunciado: str
    codigo_inicial: str
    entry_point: str
    tests_publicos: str
    tests_ocultos: str
    solucion_referencia: str
    modo: Literal["clasico", "api_viva"]
    api_oculta: str | None = None
    # api_viva: las peticiones de la exploración por defecto (todas las páginas), en orden. La
    # primera es la ruta con que arranca el panel; la validación con exploración usa todas.
    exploracion: list[str] = Field(default_factory=list)
    nivel: Nivel
    base: str | None = None
    # Marca de origen: lo escribe `variantes` (F3-SBX-07). Con `base` o `modelo_generador`, el
    # código lo escribió un LLM y no corre fuera del sandbox hasta la revisión humana.
    modelo_generador: str | None = None
    conceptos: list[str] = Field(default_factory=list)
    trampas_ia: list[str] = Field(default_factory=list)
    terminos: list[str] = Field(min_length=1)
    habilidades_esco: list[dict[str, str]] = Field(default_factory=list)
    duracion_min: int = Field(ge=10, le=180)
    tests_por_trampa: dict[str, list[str]] = Field(default_factory=dict)
    solucion_ingenua: str | None = None
    estado: Literal["borrador", "validado", "rechazado", "retirado"]
    nota_estado: str = ""
    revision_humana: RevisionHumana | None = None
    validacion_one_shot: dict | None = None


def es_generado(ficha: FichaEjercicio) -> bool:
    """¿Sus archivos (tests, fakes, API oculta) los escribió un LLM? Toda variante tiene `base`."""
    return ficha.base is not None or ficha.modelo_generador is not None


def nombres_archivos(ficha: FichaEjercicio) -> list[str]:
    """Archivos declarados que definen el ejercicio, en el orden de la huella."""
    nombres = [
        ficha.enunciado, ficha.codigo_inicial, "fakes.py", ficha.tests_publicos,
        ficha.tests_ocultos, ficha.solucion_referencia,
    ]
    if ficha.api_oculta:
        nombres.append(ficha.api_oculta)
    return nombres


def huella_archivos(exercise_dir: Path, ficha: FichaEjercicio) -> str:
    """sha256 de los archivos que definen el ejercicio, en orden fijo y con su nombre.

    Los fines de línea se normalizan a LF: con `autocrlf` el mismo commit da CRLF en Windows y
    LF en Linux, y la huella no debe cambiar por eso. La exploración entra también: la tasa medida
    con exploración vale para esas páginas.
    """
    h = hashlib.sha256()
    for nombre in nombres_archivos(ficha):
        datos = (exercise_dir / nombre).read_bytes().replace(b"\r\n", b"\n")
        h.update(f"{nombre}\n{len(datos)}\n".encode())
        h.update(datos)
    if ficha.exploracion:  # sin exploración (clásico) la huella no cambia
        h.update(f"exploracion\n{json.dumps(ficha.exploracion)}".encode())
    return h.hexdigest()


def motivos_no_elegible(exercise_dir: Path, ficha: FichaEjercicio) -> list[str]:
    """Por qué el ejercicio no puede salir en una sesión. Vacía = elegible."""
    motivos = []
    if ficha.estado != "validado":
        motivos.append(f"estado {ficha.estado}")
    v = ficha.validacion_one_shot or {}
    if v.get("aceptado") is not True:
        motivos.append("validación one-shot no aceptada")
    if ficha.modo == "api_viva" and v.get("con_exploracion") is not True:
        # Decisión del equipo (F3-SBX-03): en api_viva manda la tasa con la exploración en el prompt.
        motivos.append("validación de api_viva sin exploración")
    if ficha.modo == "api_viva" and v.get("exploracion") != ficha.exploracion:
        motivos.append("la exploración validada no es la actual")
    if ficha.estado == "validado":
        try:
            actual = huella_archivos(exercise_dir, ficha)
        except OSError as exc:
            motivos.append(f"no se pudo calcular la huella: {exc}")
        else:
            if v.get("huella_archivos") != actual:
                motivos.append("la huella de archivos no coincide con la validada")
    if ficha.revision_humana is None or not ficha.revision_humana.aprobado:
        motivos.append("sin revisión humana aprobada")
    tasa = v.get("tasa_media_fallo_ocultos")
    bajo, alto = BANDA_TASA[ficha.nivel]
    en_banda = isinstance(tasa, int | float) and (
        bajo <= tasa <= alto if ficha.nivel == "alto" else bajo <= tasa < alto
    )
    if not en_banda:
        motivos.append(f"tasa de fallo {tasa} fuera de la banda {ficha.nivel} {[bajo, alto]}")
    return motivos


def cargar_banco(exercises_dir: Path = EXERCISES_DIR) -> dict[str, FichaEjercicio]:
    """Todas las fichas `EJ-*`. Una ficha rota es un error con su id, no se salta en silencio."""
    fichas = {}
    for d in sorted(p for p in exercises_dir.glob("EJ-*") if p.is_dir()):
        try:
            ficha = FichaEjercicio.model_validate(
                json.loads((d / "exercise.json").read_text(encoding="utf-8"))
            )
        except (OSError, ValueError, ValidationError) as exc:
            raise ValueError(f"{d.name}: exercise.json inválido: {exc}") from exc
        if ficha.id != d.name:
            raise ValueError(f"{d.name}: el id de exercise.json es {ficha.id}")
        fichas[ficha.id] = ficha
    return fichas


def elegibles(exercises_dir: Path = EXERCISES_DIR) -> dict[str, FichaEjercicio]:
    return {
        id_: ficha for id_, ficha in cargar_banco(exercises_dir).items()
        if not motivos_no_elegible(exercises_dir / id_, ficha)
    }


def version_banco(fichas: Mapping[str, FichaEjercicio]) -> str:
    """sha256 de los pares (id, nivel) ordenados: identifica el banco con que se eligió."""
    pares = sorted((id_, f.nivel) for id_, f in fichas.items())
    return hashlib.sha256(json.dumps(pares, separators=(",", ":")).encode()).hexdigest()
