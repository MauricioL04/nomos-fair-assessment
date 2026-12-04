"""Recorrido E2E de una sesión: del CV crudo al puntaje final.

Encadena las fases de `phases.py` y le pasa a cada agente **solo su vista** (`view_for`): la
barrera de información la impone este código, no un prompt. El candidato real resolvería el
ejercicio con A3 y respondería a A4 en vivo; en esta versión mínima el código, el log de
interacción y las respuestas llegan como entrada, lo que permite simular sesiones (B2).

Cada sesión deja dos archivos: el registro auditable (`runs/sessions/<id>.json`, sin CV crudo
ni demografía) y la bóveda (`runs/vault/<id>.json`), la única que guarda la identidad y que
solo lee el monitor de sesgo.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

from nomos.agents import anonymizer, interviewer, judge, planner
from nomos.agents.common import ChatLLM
from nomos.config import EXERCISES_DIR
from nomos.debias.code import limpiar_eventos
from nomos.debias.detect import tapar_conocidos, terminos_de_boveda
from nomos.graph.loader import GRAPH_DIR
from nomos.orchestrator.phases import Phase, advance
from nomos.orchestrator.state import (
    Agent,
    CodeArtifact,
    Demographics,
    InteractionEvent,
    SessionState,
    Turn,
    Vacancy,
    view_for,
)
from nomos.scoring.fusion import PROVISIONAL_WEIGHTS, fuse
from nomos.scoring.weights import HierarchicalWeights
from nomos.secreto import cifrar

# Contacto y lugar que el Desesgador guardó en la bóveda: también se tapan en lo que ve el evaluador.
_ETIQUETAS_CONTACTO = {"[CORREO]", "[TELEFONO]", "[DNI]", "[URL_PERFIL]", "[DISTRITO]"}


def terminos_para_evaluador(boveda: list[tuple[str, str]]) -> list[str]:
    """Todo dato de la bóveda que no debe llegar al evaluador ni a `runs/sessions`: nombre,
    apellidos, universidad (`terminos_de_boveda`) y además contacto y distrito, tal como
    aparecían en el CV."""
    extra = [o.strip() for e, o in boveda if e in _ETIQUETAS_CONTACTO and o.strip()]
    return sorted({*terminos_de_boveda(boveda), *extra}, key=len, reverse=True)


def limpiar_para_evaluador(registro: dict, boveda: list[tuple[str, str]]) -> dict:
    """Último paso antes de mostrar o guardar un registro: tapa en todo texto (motivo de A4, id
    de la pregunta de autoría, informe de integridad, respuestas…) los datos de la bóveda y los
    correos. Un solo punto por el que pasan el registro en disco y la vista del evaluador."""
    return limpiar_eventos(registro, terminos_para_evaluador(boveda), dni_suelto=True)


def tapar_en_vista_juez(vista: dict, conocidos: list[str]) -> dict:
    """Tapa en lo que escribió el candidato (prompts a A3 y respuestas a A4) los datos de la
    bóveda que el orquestador conoce (`terminos_para_evaluador`: nombre, apellidos, universidad,
    contacto y distrito). El juez recibe la vista ya tapada y
    nunca la bóveda: el nombre suelto ("Soy Nayeli y…") el NER no lo reconoce.
    """
    if not conocidos:
        return vista
    vista = json.loads(json.dumps(vista, default=str))  # copia: el estado no cambia
    for turno in vista.get("transcript") or []:
        # Las preguntas de autoría también pueden citar identificadores personales.
        turno["text"] = tapar_conocidos(turno.get("text", ""), conocidos)
    for evento in (vista.get("artifact") or {}).get("events", []):
        if evento.get("kind") == "prompt" and "text" in evento.get("payload", {}):
            evento["payload"]["text"] = tapar_conocidos(evento["payload"]["text"], conocidos)
    return vista


def run_session(
    *,
    session_id: str,
    raw_cv: str,
    final_code: str,
    events: Sequence[InteractionEvent],
    answers: Mapping[str, str],
    llm: ChatLLM,
    models: Mapping[str, str],
    declared: Demographics | None = None,
    vacancy: Vacancy | None = None,
    weights: Sequence[float] | HierarchicalWeights = PROVISIONAL_WEIGHTS,
    exercises_dir: Path = EXERCISES_DIR,
    graph_dir: Path = GRAPH_DIR,
    use_docker: bool = True,
    use_ner: bool = True,
    runs_dir: Path | None = Path("runs"),
) -> SessionState:
    """Corre una sesión completa y devuelve el estado final.

    `answers` son las respuestas del candidato por id de pregunta; `declared`, la demografía que
    la persona declara en el consentimiento (va a la bóveda, nunca a un agente). `models` fija un
    modelo por rol (`anonymizer`, `judge`). Los pesos por defecto son provisionales (1/3).
    """
    state = SessionState(session_id=session_id, raw_cv=raw_cv, vacancy=vacancy)
    hierarchy = weights if isinstance(weights, HierarchicalWeights) else HierarchicalWeights(signals=weights)
    phase = Phase.INTAKE
    seen: dict[str, list[str]] = {}

    def view(agent: Agent) -> dict:
        v = view_for(agent, state)
        seen[agent.value] = sorted(v)
        return v

    anon = anonymizer.anonymize(
        view(Agent.ANONYMIZER), llm=llm, model=models["anonymizer"], use_ner=use_ner
    )
    state.profile = anon.profile
    state.demographics = (declared or Demographics()).model_copy(
        update={"university": anon.from_cv.university or (declared.university if declared else None)}
    )
    state.raw_cv = None  # el CV crudo no sigue en el estado: su contenido útil ya está en el perfil
    phase = advance(phase, Phase.ANONYMIZED)

    state.plan = planner.plan(view(Agent.PLANNER), graph_dir=graph_dir, exercises_dir=exercises_dir)
    state.exercise_id = state.plan.exercise_id
    phase = advance(phase, Phase.PLANNED)

    state.artifact = CodeArtifact(final_code=final_code, events=list(events))
    phase = advance(phase, Phase.CODING)

    # A4 usa el LLM solo para decidir repreguntas, y solo si hay un modelo fijado para su rol.
    interviewer_llm = llm if models.get("interviewer") else None
    conocidos = terminos_de_boveda(anon.vault)
    while (
        turn := interviewer.next_turn(
            view(Agent.INTERVIEWER), graph_dir=graph_dir, llm=interviewer_llm,
            model=models.get("interviewer"), exercises_dir=exercises_dir,
            conocidos=conocidos, use_ner=use_ner,
        )
    ) is not None:
        state.transcript.append(turn)
        answer = answers.get(turn.question_node_id or "", "")
        state.transcript.append(Turn(speaker="candidate", text=answer))
    phase = advance(phase, Phase.INTERVIEW)

    conocidos = terminos_para_evaluador(anon.vault)  # al juez, lo mismo que al evaluador
    state.signals = judge.judge(
        tapar_en_vista_juez(view(Agent.JUDGE), conocidos), llm=llm, model=models["judge"],
        exercises_dir=exercises_dir, graph_dir=graph_dir, use_docker=use_docker, use_ner=use_ner,
        weights=hierarchy, conocidos=conocidos,
    )
    phase = advance(phase, Phase.JUDGED)

    state.final_score = fuse(state.signals, hierarchy)
    view(Agent.FUSION)  # la fusión solo lee las señales; se registra lo que vio
    phase = advance(phase, Phase.FUSED)

    if runs_dir is not None:
        _write_records(state, seen, hierarchy, runs_dir, anon, use_ner=use_ner)
    return state


def _write_records(
    state: SessionState,
    seen: dict[str, list[str]],
    weights: HierarchicalWeights,
    runs_dir: Path,
    anon: anonymizer.Anonymized,
    *,
    use_ner: bool,
    extra: dict | None = None,
    secreto: bytes | None = None,
) -> None:
    # Las respuestas del candidato se guardan con la misma limpieza que recibe el juez: el
    # registro auditable no debe guardar identidad que la sesión ya había quitado.
    transcript = [
        t.model_dump() | ({"text": judge.sanitize(t.text, use_ner)} if t.speaker == "candidate" else {})
        for t in state.transcript
    ]
    audit = {
        "session_id": state.session_id,
        "fecha": datetime.now(UTC).isoformat(),
        # Qué campos del estado leyó cada agente: la barrera queda documentada por sesión.
        "vistas": seen,
        "perfil": state.profile.model_dump() if state.profile else None,
        # Qué borró el Desesgador, solo como hashes y etiquetas (paso 6).
        "desesgador": json.loads(anon.record.to_json()),
        "plan": state.plan.model_dump() if state.plan else None,
        "transcripcion": transcript,
        "senales": state.signals.model_dump() if state.signals else None,
        "pesos": list(weights.signals),
        "pesos_jerarquicos": weights.model_dump(mode="json"),
        "puntaje_final": state.final_score,
        **(extra or {}),
    }
    vault = {
        "session_id": state.session_id,
        "demografia": state.demographics.model_dump() if state.demographics else None,
        # Lo que el Desesgador quitó del CV, en claro: solo lo lee el monitor de sesgo.
        "borrado_del_cv": [{"etiqueta": e, "original": o} for e, o in anon.vault],
    }
    audit = limpiar_para_evaluador(audit, anon.vault)
    for folder, record in (("sessions", audit), ("vault", vault)):
        path = runs_dir / folder / f"{state.session_id}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        texto = json.dumps(record, ensure_ascii=False, indent=2) + "\n"
        # La bóveda va cifrada si hay secreto (datos reales); sin él, en claro (sintéticos).
        path.write_text(cifrar(secreto, texto) if folder == "vault" else texto, encoding="utf-8")
