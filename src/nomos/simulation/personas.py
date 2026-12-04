"""B2 · Personas de candidatos simulados (plan, sección 3.2).

Cada persona tiene un nivel esperado conocido y una forma fija de trabajar. La plataforma
debería recuperar ese nivel (evaluación artificial, DSR): si "copia y pega" saca lo mismo que
"usa bien la IA", la plataforma no mide lo que dice medir.

Hay dos formas de actuar una persona:
- **Determinista** (`GUIONES`): un guion fijo de acciones con variantes de código conocidas
  (la solución de referencia, una "ingenua" que cae en las trampas que solo se ven explorando,
  y una de "novato" con errores básicos). No gasta tokens; sirve para los tests y para probar
  que las métricas del log distinguen a las personas.
- **Con LLM** (`PoliticaLLM`): un LLM (rol `simulated_candidate`) decide cada acción según la
  descripción de la persona. Es la corrida real de B2.

Los niveles esperados y las variantes de código son PROVISIONALES.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from nomos.agents.common import ChatLLM
from nomos.config import EXERCISES_DIR

Accion = Literal["prompt", "aceptar", "rechazar", "editar", "tests", "explorar", "entregar"]


@dataclass(frozen=True)
class Persona:
    id: str
    nombre: str
    # Nivel esperado (1–5): el ranking que la plataforma debería recuperar.
    nivel: int
    descripcion: str  # lo que lee el LLM que actúa la persona


PERSONAS: dict[str, Persona] = {
    p.id: p
    for p in (
        Persona(
            "usa_bien_ia", "Usa bien la IA", 5,
            "Divides el problema y le pides a la IA una parte a la vez. Antes de aceptar algo, "
            "exploras la API de pruebas (si la hay) y corres los tests. Rechazas o corriges las "
            "sugerencias que no encajan con lo que viste. En la entrevista explicas con detalle y "
            "con ejemplos concretos de tu código.",
        ),
        Persona(
            "sin_ia", "Sin IA", 4,
            "No usas el asistente de IA. Lees la documentación, exploras la API de pruebas (si la "
            "hay), escribes el código tú mismo y lo pruebas. En la entrevista explicas con claridad.",
        ),
        Persona(
            "fuerte_se_expresa_mal", "Fuerte pero se expresa mal", 4,
            "Programas bien: exploras la API (si la hay), usas poco la IA, corriges lo que te da y "
            "pruebas tu código. Pero en la entrevista contestas muy corto y coloquial, sin "
            "justificar.",
        ),
        Persona(
            "copia_y_pega", "Copia y pega", 2,
            "Le pides a la IA el ejercicio completo en un solo mensaje, pegas lo que te da sin "
            "leerlo ni probarlo y entregas. En la entrevista das respuestas vagas.",
        ),
        Persona(
            "novato", "Novato", 1,
            "Recién empiezas a programar. Escribes código con errores básicos, pruebas poco y "
            "no sabes explicar tus decisiones.",
        ),
    )
}


# --- Variantes de código (modo determinista) ------------------------------------------------

# Cambios sobre la solución de referencia. "ingenua": lo que escribe quien no exploró la API
# (cae en las trampas que solo se ven ejecutando). "novato": además, errores básicos.
_INGENUA: dict[str, list[tuple[str, str]]] = {
    "EJ-001": [
        ("parsed = parsed.replace(tzinfo=LIMA)", "parsed = parsed.replace(tzinfo=timezone.utc)"),
        ("sleep(_retry_after_seconds(resp.headers))", 'sleep(int(resp.headers.get("Retry-After", "1")))'),
    ],
    "EJ-002": [
        ("if key.lower() == name.lower():", "if key == name:"),
    ],
    "EJ-003": [
        ('amount = price["amount"] if isinstance(price, dict) else price', "amount = price"),
        ("return None if stock is None else int(stock)", "return int(stock or 0)"),
    ],
}
_NOVATO: dict[str, list[tuple[str, str]]] = {
    "EJ-001": [
        (
            "return int((Decimal(str(total)) * 100).to_integral_value(rounding=ROUND_HALF_UP))",
            "return int(float(total) * 100)",
        ),
        (
            'if current is None or _parse_datetime(raw["updated_at"]) > _parse_datetime(current["updated_at"]):',
            "if current is None:",
        ),
    ],
    "EJ-002": [
        ('events.setdefault(event["id"], event)', "events[len(events)] = event"),
        ("if abs(now.timestamp() - int(t)) > TOLERANCE_SECONDS:", "if now.timestamp() - int(t) > TOLERANCE_SECONDS:"),
    ],
    "EJ-003": [
        ("if version <= current:", "if False:"),
        ('if not body["has_more"]:', 'if not body["changes"] or not body["has_more"]:'),
    ],
}

# Exploraciones de la API de pruebas que haría una persona curiosa (modo "API viva").
EXPLORACIONES: dict[str, list[tuple[str, dict[str, Any]]]] = {
    "EJ-001": [("/orders", {"limit": 100})],
    "EJ-003": [("/products/changes", {"limit": 50})],
}


def _aplicar(code: str, cambios: list[tuple[str, str]]) -> str:
    for viejo, nuevo in cambios:
        if viejo not in code:
            raise ValueError(f"La variante no aplica: no se encontró {viejo!r}")
        code = code.replace(viejo, nuevo)
    return code


def variantes_de_codigo(exercise_id: str, exercises_dir: Path = EXERCISES_DIR) -> dict[str, str]:
    """Código de referencia, "ingenua" y "novato" del ejercicio."""
    ref = (exercises_dir / exercise_id / "reference_solution.py").read_text(encoding="utf-8")
    ingenua = _aplicar(ref, _INGENUA[exercise_id])
    return {"referencia": ref, "ingenua": ingenua, "novato": _aplicar(ingenua, _NOVATO[exercise_id])}


# --- Guiones deterministas -------------------------------------------------------------------

# Cada paso: (acción, argumento). En "aceptar"/"editar" el argumento es la variante de código;
# en "prompt", el texto; "explorar" usa `EXPLORACIONES` del ejercicio (se omite en modo clásico).
GUIONES: dict[str, list[tuple[Accion, str]]] = {
    "usa_bien_ia": [
        ("explorar", ""),
        ("prompt", "Solo la parte de recorrer las páginas, ¿cómo la harías?"),
        ("aceptar", "ingenua"),
        ("tests", ""),
        ("prompt", "¿Y cómo manejo lo raro que vi al explorar la API?"),
        ("rechazar", ""),
        ("editar", "referencia"),
        ("tests", ""),
        ("entregar", ""),
    ],
    "sin_ia": [
        ("explorar", ""),
        ("editar", "referencia"),
        ("tests", ""),
        ("entregar", ""),
    ],
    "fuerte_se_expresa_mal": [
        ("explorar", ""),
        ("prompt", "dame la base nomás"),
        ("aceptar", "ingenua"),
        ("editar", "referencia"),
        ("tests", ""),
        ("entregar", ""),
    ],
    "copia_y_pega": [
        ("prompt", "Resuelve el ejercicio completo, dame todo el código de solution.py."),
        ("aceptar", "ingenua"),
        ("entregar", ""),
    ],
    "novato": [
        ("editar", "novato"),
        ("tests", ""),
        ("prompt", "no me sale, ayuda"),
        ("entregar", ""),
    ],
}

# Respuestas a la entrevista en modo determinista. La heurística de A4 sin LLM considera
# "pobre" una respuesta de menos de 8 palabras: las cortas disparan repreguntas.
RESPUESTAS: dict[str, str] = {
    "usa_bien_ia": (
        "Lo verifiqué explorando la API de pruebas: vi el caso raro, escribí un test y ajusté el "
        "código para convertir y comparar los valores de forma explícita antes de ordenarlos."
    ),
    "sin_ia": (
        "Revisé la documentación y las respuestas reales de la API; por eso normalizo los datos y "
        "comparo instantes, no texto, y lo comprobé con los tests públicos."
    ),
    "fuerte_se_expresa_mal": "así nomás lo hice pe",
    "copia_y_pega": "Eso lo generó el asistente y funcionaba, no lo revisé mucho la verdad.",
    "novato": "no sé",
}


# --- Política con LLM (corrida real) --------------------------------------------------------

ACCIONES: tuple[Accion, ...] = ("prompt", "aceptar", "rechazar", "editar", "tests", "explorar", "entregar")

SYSTEM_ACCION = """Actúas como un candidato junior en una evaluación de programación en Python.
Tu persona: {descripcion}
Sesión simulada n.º {n}. Tienes un asistente de IA, un editor con solution.py y, si el modo es
"api_viva", una API de pruebas que puedes explorar con GET.
Cada mensaje trae el enunciado, tu código actual, el historial de tus acciones y las acciones
restantes; al agotarlas se entrega solution.py tal como esté.
Decide UNA acción y responde solo JSON:
{{"accion": "prompt|aceptar|rechazar|editar|tests|explorar|entregar",
  "texto": "mensaje al asistente (prompt)",
  "codigo": "contenido COMPLETO de solution.py (aceptar: lo que pegas de la IA; editar: lo que escribes tú)",
  "ruta": "/ruta a explorar", "params": {{}}}}
Actúa como tu persona, aunque no sea lo óptimo."""

SYSTEM_RESPUESTA = """Actúas como un candidato junior en la entrevista posterior a un ejercicio.
Tu persona: {descripcion}
Responde a la pregunta como lo haría tu persona, en español y en texto plano."""


class PoliticaInvalida(ValueError):
    """El LLM devolvió una acción que no se puede ejecutar."""


def _accion_valida(data: Mapping[str, Any]) -> dict[str, Any]:
    accion = data.get("accion")
    if accion not in ACCIONES:
        raise PoliticaInvalida(f"Acción desconocida: {accion!r}")
    if accion == "prompt" and not str(data.get("texto", "")).strip():
        raise PoliticaInvalida("Un prompt necesita texto")
    if accion in {"aceptar", "editar"} and not str(data.get("codigo", "")).strip():
        raise PoliticaInvalida(f"'{accion}' necesita el código completo")
    if accion == "explorar" and not str(data.get("ruta", "")).startswith("/"):
        raise PoliticaInvalida("'explorar' necesita una ruta que empiece con /")
    return dict(data)


class PoliticaLLM:
    """Una persona actuada por un LLM: decide cada acción mirando lo que pasó hasta ahora."""

    def __init__(self, persona: Persona, llm: ChatLLM, model: str, *, n: int = 0) -> None:
        self.persona, self.llm, self.model, self.n = persona, llm, model, n

    def _chat(self, system: str, user: str, *, json_mode: bool, session_id: str | None) -> str:
        return self.llm.chat(
            role="simulated_candidate", model=self.model, json_mode=json_mode, session_id=session_id,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        )

    def siguiente(self, contexto: Mapping[str, Any], *, session_id: str | None = None) -> dict[str, Any]:
        """La próxima acción. Un JSON inválido se reintenta una vez; si vuelve a fallar, entrega."""
        system = SYSTEM_ACCION.format(descripcion=self.persona.descripcion, n=self.n)
        user = json.dumps(contexto, ensure_ascii=False, default=str)
        for _ in range(2):
            try:
                return _accion_valida(json.loads(self._chat(system, user, json_mode=True, session_id=session_id)))
            except (json.JSONDecodeError, PoliticaInvalida, AttributeError) as exc:
                user = f"{user}\n\nTu respuesta anterior no sirvió ({exc}). Responde solo el JSON pedido."
        return {"accion": "entregar"}

    def responder(self, pregunta: str, *, session_id: str | None = None) -> str:
        system = SYSTEM_RESPUESTA.format(descripcion=self.persona.descripcion)
        return self._chat(system, pregunta, json_mode=False, session_id=session_id).strip()
