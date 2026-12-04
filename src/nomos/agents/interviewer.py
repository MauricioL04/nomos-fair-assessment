"""A4 · Entrevistador GraphRAG. Fase 3.

Recuperación (sección 2.4 del plan), determinista y explicable:

1. **AST** del código final (`code_analysis.analizar`): evidencia por trampa del ejercicio, con
   la línea exacta. `cae=True` si el código muestra el patrón de fallo; `cae=False` si muestra
   la forma correcta.
2. **Selección y re-ranking** sobre el recorrido Ejercicio → TIENE_TRAMPA → PatronFalloIA ←
   SONDEA ← Pregunta: primero las trampas en las que el código cayó (¿entiende el error?),
   luego las que parece resolver (¿lo escribió o lo aceptó sin entender?) y al final las que
   no dejan rastro en el AST. Una pregunta por trampa, prefiriendo las que tienen repregunta y
   variando el nivel de Bloom.
3. **Repreguntas:** si la respuesta es pobre (nivel ≤ `UMBRAL_POBRE` según las anclas), se sigue
   la arista REPREGUNTA; como máximo una por pregunta y `MAX_REPREGUNTAS` por entrevista.
4. **Autoría:** una pregunta final que cita una línea real del código del candidato.

Cada turno guarda en `motivo` el nodo y la evidencia que lo originaron (registro, paso 8).
Pendiente para la versión completa: atribución de autoría desde el log, re-ranking vectorial
con Neo4j y generación restringida con LLM (hoy el texto es el del grafo).

Valores PROVISIONALES: `N_QUESTIONS`, `MAX_REPREGUNTAS`, `UMBRAL_POBRE` y la heurística de
respaldo sin LLM.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from nomos.agents.assistant import exercise_statement
from nomos.agents.code_analysis import Evidencia, analizar
from nomos.agents.common import (
    ChatLLM,
    RespuestaLLMInvalida,
    anchors_for_question,
    ask_json,
    follow_ups,
    question_meta,
    question_text,
    questions_for_concept,
    questions_probing,
    traps_for_exercise,
)
from nomos.config import EXERCISES_DIR
from nomos.graph.loader import GRAPH_DIR
from nomos.integridad import PREFIJO_INTEGRIDAD, bloques_autoria, pregunta_autoria
from nomos.orchestrator.state import Turn

N_QUESTIONS = 3  # preguntas del guion, sin contar repreguntas ni la de autoría (sección 9)
MAX_REPREGUNTAS = 2
UMBRAL_POBRE = 1  # nivel 0–3 de las anclas: ≤ 1 dispara la repregunta
PREFIJO_REPREGUNTA = "repregunta"
PREFIJO_AUTORIA = "autoria"

# Prioridad de una trampa según la evidencia AST (menor = antes).
_CAE, _RESUELVE, _SIN_EVIDENCIA = 0, 1, 2


@dataclass(frozen=True)
class Paso:
    question_id: str
    motivo: str
    texto: str | None = None  # None: el texto del nodo en el grafo


def planificar(
    code: str, exercise_id: str, *, graph_dir: Path = GRAPH_DIR,
    concepts_to_probe: list[str] | None = None,
    sugerencias: Sequence[str] = (), inicial: str = "",
) -> list[Paso]:
    """Guion de la entrevista: N preguntas por re-ranking y, si hay evidencia, una de autoría."""
    traps = traps_for_exercise(exercise_id, graph_dir)
    evidencia: dict[str, Evidencia] = {}
    for e in analizar(code, traps):
        # Si un detector ve ambas formas, manda la evidencia de fallo.
        if e.patron not in evidencia or (e.cae and not evidencia[e.patron].cae):
            evidencia[e.patron] = e

    def prioridad(trap: str) -> int:
        e = evidencia.get(trap)
        return _SIN_EVIDENCIA if e is None else (_CAE if e.cae else _RESUELVE)

    # El orden del plan desempatan evidencias del mismo nivel; nunca desplaza una caída AST.
    concept_questions: dict[str, tuple[int, str]] = {}
    for i, concept in enumerate(concepts_to_probe or []):
        for q in questions_for_concept(concept, graph_dir, exercise_id):
            concept_questions.setdefault(q, (i, concept))

    def concept_rank(q: str) -> int:
        return concept_questions.get(q, (len(concepts_to_probe or []), ""))[0]

    def trap_concept_rank(trap: str) -> int:
        return min((concept_rank(q) for q in questions_probing(trap, graph_dir, exercise_id)),
                   default=len(concepts_to_probe or []))

    guion: list[Paso] = []
    usadas: set[str] = set()
    blooms: set[str] = set()
    for trap in sorted(traps, key=lambda t: (prioridad(t), trap_concept_rank(t), t)):
        if len(guion) == N_QUESTIONS:
            break
        candidatas = [q for q in questions_probing(trap, graph_dir, exercise_id) if q not in usadas]
        if not candidatas:
            continue
        # Primero las que tienen repregunta (hay adónde ir si la respuesta es pobre), luego un
        # nivel de Bloom que aún no salió, y el id como desempate estable.
        q = min(
            candidatas,
            key=lambda q: (
                concept_rank(q),
                not follow_ups(q, graph_dir, exercise_id),
                question_meta(q, graph_dir)["bloom"] in blooms,
                q,
            ),
        )
        usadas.add(q)
        blooms.add(question_meta(q, graph_dir)["bloom"])
        motivo = _motivo(trap, evidencia.get(trap))
        if q in concept_questions:
            motivo += f"; concepto del plan {concept_questions[q][1]}"
        guion.append(Paso(q, motivo))

    # Sin trampas (o sin preguntas suficientes), el plan también aporta preguntas del grafo.
    for q in sorted(concept_questions, key=lambda q: (concept_rank(q), q)):
        if len(guion) == N_QUESTIONS:
            break
        if q not in usadas:
            usadas.add(q)
            guion.append(Paso(q, f"concepto del plan: {concept_questions[q][1]}"))

    preguntadas = {p.motivo.split(":")[0] for p in guion}
    autoria = _paso_autoria(evidencia, usadas, preguntadas, graph_dir, exercise_id)
    if autoria is not None:
        guion.append(autoria)
    for bloque in bloques_autoria(code, sugerencias=sugerencias, inicial=inicial) or []:
        guion.append(Paso(f"{PREFIJO_INTEGRIDAD}:{bloque.nombre}:{bloque.inicio}",
                          f"{PREFIJO_INTEGRIDAD} · bloque {bloque.nombre} (líneas {bloque.inicio}-{bloque.fin})",
                          pregunta_autoria(bloque)))
    return guion


def _motivo(trap: str, e: Evidencia | None) -> str:
    if e is None:
        return f"{trap}: trampa del ejercicio sin evidencia en el AST"
    estado = "cae" if e.cae else "parece resolverla"
    return f"{trap}: {estado} (línea {e.linea}: {e.detalle})"


def _paso_autoria(
    evidencia: dict[str, Evidencia], usadas: set[str], preguntadas: set[str], graph_dir: Path,
    exercise_id: str,
) -> Paso | None:
    """Cita una línea del código: primero una que resuelve una trampa (¿la escribió él?) y, entre
    esas, una trampa que el guion todavía no cubre."""
    for e in sorted(evidencia.values(), key=lambda e: (e.cae, e.patron in preguntadas, e.patron)):
        if not e.fragmento:
            continue
        libres = [q for q in questions_probing(e.patron, graph_dir, exercise_id) if q not in usadas]
        if not libres:
            continue
        texto = (
            f"En la línea {e.linea} de tu código escribiste `{e.fragmento}`. "
            "¿Qué hace esa línea y por qué la escribiste así?"
        )
        return Paso(libres[0], f"{PREFIJO_AUTORIA} · {e.patron} (línea {e.linea}: {e.detalle})", texto)
    return None


def nivel_respuesta(
    question_id: str, answer: str, *, llm: ChatLLM | None = None, model: str | None = None,
    session_id: str | None = None, graph_dir: Path = GRAPH_DIR,
    conocidos: list[str] = (), use_ner: bool = True,
) -> int:
    """Nivel 0–3 de una respuesta, solo para decidir si repreguntar (no entra al puntaje).

    Con LLM, se califica contra las anclas de la pregunta; sin LLM, una heurística de respaldo:
    vacía, "no sé" o menos de 8 palabras cuenta como pobre.
    """
    if llm is not None and model:
        from nomos.agents.judge import sanitize
        from nomos.debias.detect import tapar_conocidos

        answer = sanitize(tapar_conocidos(answer, conocidos), use_ner)
        anchors = anchors_for_question(question_id, graph_dir)
        data = ask_json(
            llm, role="interviewer", model=model, session_id=session_id,
            system=(
                "Clasifica la respuesta del candidato con las anclas dadas. Responde solo JSON: "
                '{"nivel": entero de 0 a 3}.'
            ),
            user=json.dumps(
                {"pregunta": question_text(question_id, graph_dir), "respuesta": answer, "anclas": anchors},
                ensure_ascii=False,
            ),
        )
        nivel = data.get("nivel")
        if not isinstance(nivel, int) or isinstance(nivel, bool) or not 0 <= nivel <= 3:
            raise RespuestaLLMInvalida(f"El entrevistador recibió un nivel inválido: {data}")
        return nivel
    palabras = re.findall(r"\w+", answer.lower())
    if not palabras or re.search(r"\bno s[eé]\b", answer.lower()):
        return 0
    return 0 if len(palabras) < 8 else 2


def next_turn(
    view: dict, *, graph_dir: Path = GRAPH_DIR, llm: ChatLLM | None = None, model: str | None = None,
    exercises_dir: Path = EXERCISES_DIR,
    conocidos: list[str] = (), use_ner: bool = True,
) -> Turn | None:
    """Devuelve el siguiente turno del entrevistador, o None cuando termina el guion.

    Sin estado propio: el guion se recalcula desde la vista (determinista) y el avance se lee
    de la transcripción.
    """
    artifact = view.get("artifact") or {}
    _, inicial = exercise_statement(view["exercise_id"], exercises_dir)
    guion = planificar(
        artifact.get("final_code", ""), view["exercise_id"], graph_dir=graph_dir,
        concepts_to_probe=(view.get("plan") or {}).get("concepts_to_probe", []),
        sugerencias=[e["payload"].get("text", "") for e in artifact.get("events", [])
                     if e["kind"] == "suggestion"], inicial=inicial,
    )
    transcript = view["transcript"]
    preguntas = [t for t in transcript if t["speaker"] == "interviewer"]
    hechas = {t["question_node_id"] for t in preguntas}

    if transcript and transcript[-1]["speaker"] == "candidate" and preguntas:
        ultima = preguntas[-1]
        repreguntas = sum(1 for t in preguntas if (t.get("motivo") or "").startswith(PREFIJO_REPREGUNTA))
        es_principal = not (ultima.get("motivo") or "").startswith(
            (PREFIJO_REPREGUNTA, PREFIJO_AUTORIA, PREFIJO_INTEGRIDAD))
        if es_principal and ultima["question_node_id"] and repreguntas < MAX_REPREGUNTAS:
            en_guion = {p.question_id for p in guion}
            hijas = [
                q for q in follow_ups(ultima["question_node_id"], graph_dir, view["exercise_id"])
                if q not in hechas and q not in en_guion
            ]
            if hijas:
                nivel = nivel_respuesta(
                    ultima["question_node_id"], transcript[-1]["text"], llm=llm, model=model,
                    session_id=view.get("session_id"), graph_dir=graph_dir,
                    conocidos=conocidos, use_ner=use_ner,
                )
                if nivel <= UMBRAL_POBRE:
                    return Turn(
                        speaker="interviewer",
                        text=question_text(hijas[0], graph_dir),
                        question_node_id=hijas[0],
                        motivo=f"{PREFIJO_REPREGUNTA} de {ultima['question_node_id']} (nivel {nivel})",
                    )

    for paso in guion:
        if paso.question_id not in hechas:
            return Turn(
                speaker="interviewer",
                text=paso.texto or question_text(paso.question_id, graph_dir),
                question_node_id=paso.question_id,
                motivo=paso.motivo,
            )
    return None
