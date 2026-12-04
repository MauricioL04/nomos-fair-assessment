"""Paso 4 del Desesgador: reescritura del CV ya limpio a un esquema cerrado.

El LLM recibe solo el texto que dejaron los pasos 1–3: nunca ve el nombre ni lo que se borró
(*Bias in the Tails*, 2026: el nombre cambia el encuadre del resumen). Su salida se valida con
un esquema cerrado, sin campos libres por donde se cuele la identidad; si no cumple, se
reintenta una vez y después se falla con un error claro.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

# Recibe la conversación y devuelve el texto de la respuesta (JSON).
LLM = Callable[[list[dict[str, str]]], str]


class Proyecto(BaseModel):
    model_config = ConfigDict(extra="forbid")

    summary: str = Field(max_length=300)
    technologies: list[str] = Field(default_factory=list)


class PerfilNeutro(BaseModel):
    """Perfil que ven A2 y el adivinador: solo información técnica (ejemplo en la sección 2.9)."""

    model_config = ConfigDict(extra="forbid")

    skills: list[str] = Field(default_factory=list)
    technologies: list[str] = Field(default_factory=list)
    projects: list[Proyecto] = Field(default_factory=list)
    experience_months: int = Field(ge=0, le=600)

    @model_validator(mode="before")
    @classmethod
    def _sin_nivel_educativo(cls, data: Any) -> Any:
        # P1.17 (F3-ANO-05): el nivel educativo era proxy del tier y del género y nadie lo usaba.
        # Si llega (perfiles guardados o caché anteriores), se descarta; lo demás sigue prohibido.
        if isinstance(data, dict) and "education_level" in data:
            data = {k: v for k, v in data.items() if k != "education_level"}
        return data


class ReescrituraInvalida(ValueError):
    """El LLM no devolvió un perfil válido ni al reintentar."""


SYSTEM_PROMPT = """Conviertes un CV en un perfil técnico estructurado.
El CV ya está anonimizado: las etiquetas entre corchetes ([CANDIDATO], [UNIVERSIDAD], [DISTRITO]...)
reemplazan datos personales. No intentes adivinarlos ni los menciones.

Responde SOLO con un objeto JSON con exactamente estas claves:
- "skills": lista de habilidades técnicas (p. ej. "APIs REST", "SQL", "pruebas unitarias").
- "technologies": lista de lenguajes, frameworks y herramientas.
- "projects": lista de objetos {"summary": resumen técnico de una frase, "technologies": lista}.
- "experience_months": meses totales de experiencia laboral en software (entero; 0 si no hay).

No incluyas nombres de personas, instituciones, empresas, lugares, fechas, género ni nivel educativo.
Describe los proyectos y la experiencia solo por lo técnico."""


def _mensajes(texto_limpio: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": texto_limpio},
    ]


def reescribir(texto_limpio: str, llm: LLM, *, intentos: int = 2) -> tuple[PerfilNeutro, int]:
    """Reescribe el texto limpio a `PerfilNeutro`; devuelve el perfil y cuántos intentos usó.

    Si la respuesta no es JSON válido o no cumple el esquema (incluidos campos extra), se le
    devuelve el error al LLM y se reintenta; tras `intentos` fallos lanza `ReescrituraInvalida`.
    """
    messages = _mensajes(texto_limpio)
    error = ""
    for intento in range(1, intentos + 1):
        respuesta = llm(messages)
        try:
            return PerfilNeutro.model_validate(json.loads(respuesta)), intento
        except (json.JSONDecodeError, ValidationError) as exc:
            error = str(exc)
            messages = [
                *messages,
                {"role": "assistant", "content": respuesta},
                {
                    "role": "user",
                    "content": f"La respuesta no cumple el esquema:\n{error}\n"
                    "Devuelve solo el objeto JSON corregido, con exactamente las claves pedidas.",
                },
            ]
    raise ReescrituraInvalida(f"El LLM no devolvió un perfil válido en {intentos} intentos: {error}")


def llm_desde_cliente(client, model: str, *, session_id: str | None = None) -> LLM:
    """Adapta `LLMClient` (temperatura 0, registro y caché) a la firma que usa `reescribir`."""

    def llm(messages: list[dict[str, str]]) -> str:
        return client.chat(
            role="anonymizer", model=model, messages=messages, json_mode=True, session_id=session_id
        )

    return llm
