"""Piezas compartidas por los agentes: LLM inyectable, respuestas JSON y consultas al grafo.

El LLM se inyecta: en producción es `LLMClient` (registro, caché, modelo fijado por rol); en
los tests es un falso que no gasta tokens. Las consultas al grafo leen los CSV semilla, que son
la fuente de verdad de Neo4j, para que el flujo E2E corra sin levantar la base de datos.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Protocol

from nomos.graph.loader import GRAPH_DIR, read_nodes, read_relationships
from nomos.llm.huella import huella_llamada


class RespuestaLLMInvalida(ValueError):
    """La respuesta de un modelo no cumple JSON o el esquema solicitado."""


class ChatLLM(Protocol):
    """Lo mínimo que un agente necesita de un LLM. `LLMClient` lo cumple."""

    def chat(
        self, *, role: str, model: str, messages: list[dict[str, str]], json_mode: bool = False,
        session_id: str | None = None,
    ) -> str: ...


def ask_json(
    llm: ChatLLM, *, role: str, model: str, system: str, user: str, session_id: str | None = None
) -> dict[str, Any]:
    """Pide una respuesta JSON y la parsea; una salida que no es JSON es un error, no un 0."""
    return ask_json_auditable(
        llm, role=role, model=model, system=system, user=user, session_id=session_id
    )[0]


def ask_json_auditable(
    llm: ChatLLM, *, role: str, model: str, system: str, user: str, session_id: str | None = None
) -> tuple[dict[str, Any], dict[str, str]]:
    """Como `ask_json`, y además la llamada: rol, modelo y huella (la clave de la caché y el
    `request_hash` del registro JSONL), para enlazar cada nota con la consulta que la produjo."""
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    llamada = {"rol": role, "modelo": model, "huella": huella_llamada(model, messages, json_mode=True)}
    text = llm.chat(
        role=role,
        model=model,
        messages=messages,
        json_mode=True,
        session_id=session_id,
    )
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise RespuestaLLMInvalida(f"El LLM del rol '{role}' no devolvió JSON: {text[:200]!r}") from exc
    if not isinstance(data, dict):
        raise RespuestaLLMInvalida(f"El LLM del rol '{role}' devolvió {type(data).__name__}, no un objeto")
    return data, llamada


def _edges(graph_dir: Path, rel_type: str) -> list[dict[str, str]]:
    return [r for r in read_relationships(graph_dir) if r["type"] == rel_type]


def concepts_for_exercise(exercise_id: str, graph_dir: Path = GRAPH_DIR) -> list[str]:
    """Ejercicio -REQUIERE-> Concepto."""
    return [r["to_id"] for r in _edges(graph_dir, "REQUIERE") if r["from_id"] == exercise_id]


def questions_for_exercise(exercise_id: str, graph_dir: Path = GRAPH_DIR) -> list[str]:
    """Ejercicio -TIENE_TRAMPA-> PatronFalloIA <-SONDEA- Pregunta, en orden de trampa y sin repetir.

    Es el recorrido multi-salto que usará A4 con Neo4j (sección 2.4 del plan).
    """
    traps = sorted(r["to_id"] for r in _edges(graph_dir, "TIENE_TRAMPA") if r["from_id"] == exercise_id)
    probes = _edges(graph_dir, "SONDEA")
    questions: list[str] = []
    for trap in traps:
        for q in sorted(
            r["from_id"] for r in probes if r["to_id"] == trap
            and question_exercise(r["from_id"], graph_dir) in (None, exercise_id)
        ):
            if q not in questions:
                questions.append(q)
    return questions


def question_text(question_id: str, graph_dir: Path = GRAPH_DIR) -> str:
    return next(row["texto"] for row in read_nodes(graph_dir)["Pregunta"] if row["id"] == question_id)


def anchors_for_question(question_id: str, graph_dir: Path = GRAPH_DIR) -> dict[str, dict[int, str]]:
    """Anclas 0–3 de una pregunta, agrupadas por criterio: {criterio: {nivel: texto}}."""
    anchors: dict[str, dict[int, str]] = {}
    for row in read_nodes(graph_dir)["AnclaRubrica"]:
        if row["pregunta"] == question_id:
            anchors.setdefault(row["criterio"], {})[int(row["nivel"])] = row["texto"]
    return anchors


def traps_for_exercise(exercise_id: str, graph_dir: Path = GRAPH_DIR) -> list[str]:
    """Ejercicio -TIENE_TRAMPA-> PatronFalloIA, ordenadas por id."""
    return sorted(r["to_id"] for r in _edges(graph_dir, "TIENE_TRAMPA") if r["from_id"] == exercise_id)


def questions_probing(
    node_id: str, graph_dir: Path = GRAPH_DIR, exercise_id: str | None = None,
) -> list[str]:
    """Preguntas que SONDEAN un nodo (PatronFalloIA, ErrorTipico o Concepto), ordenadas por id."""
    return sorted(
        r["from_id"] for r in _edges(graph_dir, "SONDEA") if r["to_id"] == node_id
        and (exercise_id is None
             or question_exercise(r["from_id"], graph_dir) in (None, exercise_id))
    )


def questions_for_concept(
    concept: str, graph_dir: Path = GRAPH_DIR, exercise_id: str | None = None,
) -> list[str]:
    """Pregunta SONDEA Concepto o su ErrorTipico, conservando el filtro de ejercicio."""
    nodes = {concept} | {
        r["to_id"] for r in _edges(graph_dir, "TIENE_ERROR_TIPICO") if r["from_id"] == concept
    }
    return sorted({q for node in nodes for q in questions_probing(node, graph_dir, exercise_id)})


def follow_ups(
    question_id: str, graph_dir: Path = GRAPH_DIR, exercise_id: str | None = None,
) -> list[str]:
    """Pregunta -REPREGUNTA-> Pregunta hija, en el orden del grafo."""
    return [
        r["to_id"] for r in _edges(graph_dir, "REPREGUNTA") if r["from_id"] == question_id
        and (exercise_id is None
             or question_exercise(r["to_id"], graph_dir) in (None, exercise_id))
    ]


def question_meta(question_id: str, graph_dir: Path = GRAPH_DIR) -> dict[str, str]:
    """Fila del nodo Pregunta: texto, bloom y dificultad."""
    return next(row for row in read_nodes(graph_dir)["Pregunta"] if row["id"] == question_id)


def question_exercise(question_id: str, graph_dir: Path = GRAPH_DIR) -> str | None:
    """Ejercicio dueño de la pregunta; None indica una pregunta genérica."""
    return question_meta(question_id, graph_dir).get("ejercicio") or None
