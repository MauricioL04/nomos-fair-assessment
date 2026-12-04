"""A3 · Asistente de código. Fase 2.

Responde a los prompts del candidato durante el ejercicio. Cada prompt, sugerencia,
aceptación, rechazo y edición se registra como InteractionEvent (insumo de S2).

Ve el enunciado del ejercicio, el código actual y la conversación previa (todo sale de su vista:
`exercise_id` y `artifact`); nunca el CV, el perfil, el plan ni la demografía. No tiene
guardarraíles artificiales: la tesis permite usar la IA libremente y mide *cómo* se usa.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from nomos.agents.common import ChatLLM
from nomos.config import EXERCISES_DIR
from nomos.debias.code import codigo_para_asistente
from nomos.debias.detect import tapar_conocidos
from nomos.orchestrator.state import InteractionEvent

SYSTEM_PROMPT = (
    "Eres un asistente de programación en Python. Ayudas a una persona a resolver el ejercicio "
    "de abajo como lo haría un asistente de IA común: responde lo que te pida, con código si "
    "hace falta.\n\n## Enunciado\n{enunciado}\n\n## Código inicial\n```python\n{inicial}\n```"
)


def exercise_statement(exercise_id: str, exercises_dir: Path = EXERCISES_DIR) -> tuple[str, str]:
    """Enunciado y código inicial tal como los ve el candidato."""
    ex_dir = exercises_dir / exercise_id
    meta = json.loads((ex_dir / "exercise.json").read_text(encoding="utf-8"))
    enunciado = (ex_dir / meta["enunciado"]).read_text(encoding="utf-8")
    inicial = (ex_dir / meta["codigo_inicial"]).read_text(encoding="utf-8")
    return enunciado, inicial


def _history(events: list[dict]) -> list[dict[str, str]]:
    """Conversación previa a partir del log: prompts del candidato y sugerencias de la IA."""
    roles = {"prompt": "user", "suggestion": "assistant"}
    return [
        {"role": roles[e["kind"]], "content": e["payload"].get("text", "")}
        for e in events
        if e["kind"] in roles
    ]


def respond(
    view: dict,
    prompt: str,
    *,
    llm: ChatLLM,
    model: str,
    exercises_dir: Path = EXERCISES_DIR,
    now: datetime | None = None,
    conocidos: list[str] = (),
    use_ner: bool = True,
) -> list[InteractionEvent]:
    """Responde un prompt y devuelve los dos eventos a registrar: el prompt y la sugerencia."""
    enunciado, inicial = exercise_statement(view["exercise_id"], exercises_dir)
    artifact = view["artifact"] or {}
    from nomos.agents.judge import sanitize

    def clean(text):
        return sanitize(tapar_conocidos(text, conocidos), use_ner)

    code = codigo_para_asistente(artifact.get("final_code", ""), conocidos)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT.format(enunciado=enunciado, inicial=inicial)},
        *[{**m, "content": clean(m["content"]) if m["role"] == "user"
           else tapar_conocidos(m["content"], conocidos)}
          for m in _history(artifact.get("events", []))],
        {"role": "user", "content": f"{clean(prompt)}\n\n## Mi código actual\n```python\n{code}\n```"},
    ]
    answer = llm.chat(role="assistant", model=model, messages=messages, session_id=view["session_id"])
    ts = now or datetime.now(UTC)
    return [
        InteractionEvent(ts=ts, kind="prompt", payload={"text": prompt}),
        InteractionEvent(ts=ts, kind="suggestion", payload={"text": answer}),
    ]
