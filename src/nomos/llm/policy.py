"""Política de enrutamiento por sensibilidad: qué modelos pueden recibir qué datos.

Los modelos se eligen por rol (`Settings.model_<rol>`), pero lo que importa para la privacidad
es qué datos le llegan a cada rol. Esta política declara, por rol, un nivel de sensibilidad y,
por nivel, qué prefijos de modelo están permitidos. No elige modelos ni toca prompts ni
puntajes: solo verifica, al construir el Runtime y en cada llamada de `LLMClient`/`JevClient`,
que un rol que ve datos personales no apunte a un modelo que el tesista no autorizó.

Niveles:
- `pii`: el rol ve el CV crudo o texto derivado de él con riesgo de dato personal residual
  (el anonimizador recibe el CV ya redactado por reglas/NER, que pueden dejar pasar algo).
- `sintetico`: recibe CVs completos con nombre, universidad y género, pero siempre ficticios
  (B1, J2). Si algún día recibe CVs reales, hay que pasarlo a `pii`.
- `anonimo`: solo ejercicios, código, transcripción sanitizada o el perfil neutro.

Un rol que no está en `NIVEL_POR_ROL` se trata como `pii` (falla cerrado).

Modos (`LLM_POLITICA_MODO`): `bloquear` lanza `ModeloNoPermitido`; `advertir` emite una
`AdvertenciaSensibilidad` y deja pasar la llamada; `desactivada` no verifica nada.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from typing import Literal

from nomos.config import Settings

Nivel = Literal["pii", "sintetico", "anonimo"]

# Qué datos ve cada rol (inventario del 2026-09-24, ver la vista `view_for` de cada agente).
NIVEL_POR_ROL: dict[str, Nivel] = {
    # A1: su vista tiene el CV crudo; el LLM recibe el texto tras los pasos 1–3 del Desesgador.
    "anonymizer": "pii",
    # Comparador "IA actual": lee CVs crudos a propósito, hoy solo los ficticios de B1.
    "baseline_screener": "sintetico",
    # J2 (control positivo de Jev): CVs crudos ficticios.
    "leak_detector_control": "sintetico",
    # J1: Jev adivina la identidad desde el perfil neutro.
    "leak_detector": "anonimo",
    "planner": "anonimo",  # perfil neutro y vacante (hoy sin LLM)
    "assistant": "anonimo",  # código, historial y prompt sanitizados antes del envío
    "interviewer": "anonimo",  # respuesta sanitizada antes del envío
    "judge": "anonimo",  # código, eventos y transcripción sanitizados
    "judge_comparator": "anonimo",  # J3 (aún sin llamadas)
    "simulated_candidate": "anonimo",  # B2: personas ficticias frente al ejercicio
    "exercise_generator": "anonimo",  # solo el ejercicio base, sin perfiles
    "one_shot_validation": "anonimo",  # solo el enunciado del ejercicio
}


class ModeloNoPermitido(RuntimeError):
    """Un rol apunta a un modelo que su nivel de sensibilidad no permite."""


class AdvertenciaSensibilidad(UserWarning):
    """Igual que `ModeloNoPermitido`, en modo `advertir`: la llamada sigue."""


def nivel_de(rol: str) -> Nivel:
    return NIVEL_POR_ROL.get(rol, "pii")


def _lista(valor: str) -> tuple[str, ...]:
    return tuple(p.strip() for p in valor.split(",") if p.strip())


def permitidos(settings: Settings) -> dict[Nivel, tuple[str, ...]]:
    return {
        "pii": _lista(settings.llm_permitidos_pii),
        "sintetico": _lista(settings.llm_permitidos_sintetico),
        "anonimo": _lista(settings.llm_permitidos_anonimo),
    }


def modelo_permitido(modelo: str, prefijos: tuple[str, ...]) -> bool:
    """`*` permite cualquier modelo; si no, el id del modelo debe empezar por algún prefijo."""
    return any(p == "*" or modelo.startswith(p) for p in prefijos)


def verificar(rol: str, modelo: str, settings: Settings) -> str | None:
    """Verifica un par rol → modelo. Devuelve el problema (o None) según el modo configurado.

    Un modelo vacío no se verifica: el cliente ya falla con "No hay modelo configurado".
    """
    if settings.llm_politica_modo == "desactivada" or not modelo:
        return None
    nivel = nivel_de(rol)
    prefijos = permitidos(settings)[nivel]
    if modelo_permitido(modelo, prefijos):
        return None
    problema = (
        f"El rol '{rol}' (nivel {nivel}) apunta a '{modelo}', que no está en los permitidos "
        f"para {nivel}: {list(prefijos) or 'ninguno'} (LLM_PERMITIDOS_{nivel.upper()})"
    )
    if settings.llm_politica_modo == "bloquear":
        raise ModeloNoPermitido(problema)
    warnings.warn(problema, AdvertenciaSensibilidad, stacklevel=3)
    return problema


def verificar_modelos(modelos: Mapping[str, str], settings: Settings) -> list[str]:
    """Verifica todos los roles de un Runtime al construirlo; devuelve las advertencias."""
    return [p for rol, modelo in modelos.items() if (p := verificar(rol, modelo, settings))]
