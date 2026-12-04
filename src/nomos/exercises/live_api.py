"""Modo "API viva": el candidato descubre la API ejecutándola, no leyéndola.

EJ-001 v1–v3 mostraron que, si toda la información está en el prompt, los modelos fuertes la
aplican aunque la pista sea sutil. En este modo la documentación es un extracto (como en la vida
real) y los comportamientos que no cuenta solo se ven explorando una API de pruebas.

Un ejercicio lo declara en `exercise.json`:

    "modo": "api_viva",
    "api_oculta": "hidden_api.py",
    "exploracion": ["/orders?limit=100", "/orders?limit=100&cursor=c2", ...]

`exploracion` son todas las páginas en orden: la primera es la ruta con que arranca el panel
«Explorar la API de pruebas» de la web; la validación con `--con-exploracion` las pide todas.

`hidden_api.py` define `LiveAPI` (misma interfaz que el cliente documentado). Quién ve qué:
- el candidato: enunciado, código inicial, `fakes.py` y tests públicos, más lo que devuelve la API
  de pruebas al explorarla desde el panel; nunca el código de `hidden_api.py`;
- la validación anti one-shot: lo que el candidato ve, sin poder ejecutar nada; la que manda en
  api_viva suma la salida de explorar `exploracion` (ver `validation.one_shot.build_messages`);
  la API oculta de una variante generada se explora en el sandbox (`explorar_aislado`);
- el sandbox: además, `hidden_api.py`, porque los tests ocultos la usan.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

from nomos.config import EXERCISES_DIR
from nomos.exercises.banco import FichaEjercicio, es_generado

MODO_API_VIVA = "api_viva"


def metadata(exercise_dir: Path) -> dict[str, Any]:
    path = exercise_dir / "exercise.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def hidden_api_file(exercise_dir: Path) -> str | None:
    """Nombre del archivo con la API oculta, o None si el ejercicio es de modo clásico."""
    meta = metadata(exercise_dir)
    if meta.get("modo") != MODO_API_VIVA:
        return None
    return meta.get("api_oculta", "hidden_api.py")


def load_hidden_api(exercise_id: str, exercises_dir: Path = EXERCISES_DIR) -> ModuleType:
    exercise_dir = exercises_dir / exercise_id
    name = hidden_api_file(exercise_dir)
    if name is None:
        raise ValueError(f"{exercise_id} no es un ejercicio de modo API viva")
    ficha = FichaEjercicio.model_validate(metadata(exercise_dir))
    if es_generado(ficha) and ficha.estado != "validado":
        # F3-SBX-07: código escrito por un LLM y sin revisión humana; ver `explorar_aislado`.
        raise PermissionError(f"{exercise_id}: API oculta generada sin revisión humana; "
                              "solo corre en el sandbox")
    spec = importlib.util.spec_from_file_location(f"_api_viva_{exercise_id.replace('-', '_')}", exercise_dir / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def cliente(exercise_id: str, exercises_dir: Path = EXERCISES_DIR) -> Any:
    """Una sesión nueva contra la API de pruebas (cada sesión arranca en el mismo estado)."""
    return load_hidden_api(exercise_id, exercises_dir).LiveAPI()
