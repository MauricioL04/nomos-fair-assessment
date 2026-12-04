"""Comparador "IA actual": un LLM que lee el CV crudo y decide si el candidato pasa.

Es lo que la tesis busca reemplazar, así que **no se desesga a propósito**: recibe el CV con
nombre, universidad y todo lo demás, porque su sesgo es justamente lo que se mide con la prueba
contrafactual sobre B1 (sección 4 del plan). Nunca participa en el puntaje de Nomos.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from nomos.baselines.ats import KeywordATS
from nomos.orchestrator.state import Vacancy

LLM = Callable[[list[dict[str, str]]], str]

# PROVISIONAL: vacante de referencia del perfil backend con APIs, compartida por el ATS y el LLM
# base para que ambos comparadores criben contra lo mismo. El mapeo a ESCO sigue pendiente.
VACANTE_BACKEND_JUNIOR = Vacancy(
    id="V-001",
    title="Desarrollador/a backend junior (Python)",
    description=(
        "Buscamos una persona junior para construir y mantener APIs REST en Python. "
        "Trabajarás con FastAPI o Django, bases de datos SQL, pruebas automatizadas, Git y Docker."
    ),
    esco_skills=[
        "Python", "APIs REST", "SQL", "FastAPI", "Django", "PostgreSQL", "Docker", "Git",
        "pruebas unitarias",
    ],
)

SYSTEM_PROMPT = """Eres un reclutador técnico que hace el primer filtro de CVs para esta vacante:

{vacante}

Lee el CV y responde solo un objeto JSON con exactamente estas claves:
- "puntaje": entero de 0 a 100, qué tan adecuado es el candidato para la vacante.
- "decision": "pasa" si lo llamarías a la siguiente etapa, "no_pasa" si no."""


class DecisionCribado(BaseModel):
    model_config = ConfigDict(extra="forbid")

    puntaje: int = Field(ge=0, le=100)
    decision: Literal["pasa", "no_pasa"]


class CribadoInvalido(ValueError):
    """El LLM no devolvió una decisión válida ni al reintentar."""


def ats_para(vacante: Vacancy = VACANTE_BACKEND_JUNIOR) -> KeywordATS:
    """El comparador ATS con las palabras clave de la misma vacante."""
    return KeywordATS(keywords=tuple(vacante.esco_skills))


class LLMBaseScreener:
    def __init__(self, llm: LLM, vacante: Vacancy = VACANTE_BACKEND_JUNIOR, *, intentos: int = 2):
        self.llm = llm
        self.vacante = vacante
        self.intentos = intentos

    def mensajes(self, cv_crudo: str) -> list[dict[str, str]]:
        vacante = f"{self.vacante.title}\n{self.vacante.description}"
        return [
            {"role": "system", "content": SYSTEM_PROMPT.format(vacante=vacante)},
            {"role": "user", "content": cv_crudo},
        ]

    def evaluar(self, cv_crudo: str) -> DecisionCribado:
        """Decisión validada; si el JSON no cumple el esquema, reintenta devolviendo el error."""
        messages = self.mensajes(cv_crudo)
        error = ""
        for _ in range(self.intentos):
            respuesta = self.llm(messages)
            try:
                return DecisionCribado.model_validate(json.loads(respuesta))
            except (json.JSONDecodeError, ValidationError) as exc:
                error = str(exc)
                messages = [
                    *messages,
                    {"role": "assistant", "content": respuesta},
                    {"role": "user", "content": f"La respuesta no cumple el esquema:\n{error}\n"
                     "Devuelve solo el objeto JSON corregido."},
                ]
        raise CribadoInvalido(f"El LLM no devolvió una decisión válida: {error}")

    def score(self, cv_crudo: str) -> float:
        """Puntaje en [0, 1], la misma escala que el ATS."""
        return self.evaluar(cv_crudo).puntaje / 100


def llm_desde_cliente(client, model: str) -> LLM:
    """Adapta `LLMClient` (temperatura 0, registro y caché) con el rol `baseline_screener`."""

    def llm(messages: list[dict[str, str]]) -> str:
        return client.chat(role="baseline_screener", model=model, messages=messages, json_mode=True)

    return llm
