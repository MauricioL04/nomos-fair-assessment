"""Métricas deterministas del log de interacción con el asistente (insumo de S2).

No son el puntaje de S2 (ese lo da el juez con su rúbrica), sino hechos contables del log que
acompañan la calificación y permiten auditarla: cuánto se le pidió a la IA, cuánto código se
tomó de ella frente a lo escrito a mano y si lo aceptado se verificó con tests. Las
definiciones son PROVISIONALES hasta validar la rúbrica de S2 con expertos.

Convenciones del log (las produce `orchestrator.live`):
- `prompt` / `suggestion`: `payload["text"]`.
- `accept`: el candidato pega código de una sugerencia; `payload["chars"]` = caracteres pegados.
- `edit`: el candidato escribe; `payload["inserted"]` = caracteres insertados a mano.
- `run_tests`: `payload["passed"]`, `payload["total"]`.
- `explore`: una petición a la API de pruebas (modo "API viva"): `payload["path"]`,
  `payload["params"]`, `payload["status"]`.
- `time_start`: se mostró el enunciado; `payload["limit_s"]` = límite en segundos (None: sin
  límite).
- `time_expired`: venció el tiempo y el código se entregó solo; `payload["deadline"]` (ISO 8601)
  es el instante del vencimiento.

Las métricas de tiempo son DESCRIPTIVAS: solo se reportan al evaluador (`metricas_interaccion`
y registro auditable). No entran a S1, S2, S3 ni a la fusión; cómo ponderar el tiempo es una
decisión metodológica pendiente. La entrega manual no deja evento en el log (el log completo va
al juez de S2 y un evento nuevo cambiaría su entrada): su instante llega aparte, en
`submitted_at`.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import datetime

from nomos.orchestrator.state import InteractionEvent

# El mismo bloque que `web/app.js` (`partes`) ofrece para insertar en el editor.
_BLOQUE_CODIGO = re.compile(r"```[\w-]*\n.*?```", re.DOTALL)


def uso_ia(events: Sequence[dict]) -> bool:
    """¿S2 aplica? (P1.15) Sí si hay al menos un `accept` o `reject` y alguna `suggestion`
    anterior a él trae un bloque de código (la web solo decide sobre bloques, y un bloque sigue
    ofrecido aunque lleguen respuestas sin código después). Un prompt solo («hola»), respuestas
    sin código o una sugerencia sin decisión no cuentan. `events` en forma de dict (como los ve
    el juez).
    """
    con_codigo = False
    for e in events:
        if e.get("kind") == "suggestion":
            texto = str(e.get("payload", {}).get("text", ""))
            con_codigo = con_codigo or bool(_BLOQUE_CODIGO.search(texto))
        elif e.get("kind") in {"accept", "reject"} and con_codigo:
            return True
    return False


@dataclass(frozen=True)
class InteractionMetrics:
    prompts: int
    sugerencias: int
    aceptadas: int
    rechazadas: int
    ejecuciones_tests: int
    # Peticiones a la API de pruebas (solo modo "API viva"): investigar antes de pedir o aceptar.
    exploraciones: int
    # Caracteres pegados desde la IA / (pegados + escritos a mano); None si no hubo código.
    proporcion_codigo_ia: float | None
    # Aceptaciones seguidas de una ejecución de tests antes del siguiente prompt o sugerencia.
    aceptaciones_verificadas: int
    # aceptadas / (aceptadas + rechazadas); None si nunca decidió sobre una sugerencia.
    tasa_aceptacion: float | None
    # --- Tiempo (descriptivo; no pondera en ningún puntaje) ---
    # Límite del ejercicio en segundos (payload de `time_start`); None si no hubo límite.
    tiempo_limite_s: int | None = None
    # Segundos desde `time_start` hasta la entrega (manual o automática); None si no hay
    # `time_start` o el ejercicio sigue abierto.
    tiempo_usado_s: float | None = None
    # tiempo_usado_s / tiempo_limite_s; None si falta alguno de los dos.
    fraccion_tiempo_usado: float | None = None
    # True si el código se entregó solo al vencer el tiempo (`time_expired`).
    entrega_automatica: bool = False
    # Sugerencias de A3 sin texto (p. ej. el modelo agotó `max_tokens` razonando): falla de la
    # plataforma, no del candidato.
    respuestas_asistente_vacias: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def _verified(events: Sequence[InteractionEvent], i: int) -> bool:
    """¿La aceptación en la posición i se probó antes de volver a pedirle algo a la IA?"""
    for e in events[i + 1 :]:
        if e.kind == "run_tests":
            return True
        if e.kind in {"prompt", "suggestion"}:
            return False
    return False


def _end_of_exercise(
    events: Sequence[InteractionEvent], submitted_at: datetime | None
) -> datetime | None:
    """Fin del ejercicio: el vencimiento (`time_expired`) o la entrega manual (`submitted_at`).

    Se usa el `deadline` del payload y no el `ts` del evento: el vencimiento se detecta al
    llegar la siguiente petición, que puede ser bastante después.
    """
    for e in events:
        if e.kind == "time_expired":
            deadline = e.payload.get("deadline")
            return datetime.fromisoformat(deadline) if deadline else e.ts
    return submitted_at


def _time_metrics(events: Sequence[InteractionEvent], submitted_at: datetime | None) -> dict:
    start = next((e for e in events if e.kind == "time_start"), None)
    limit = start.payload.get("limit_s") if start else None
    end = _end_of_exercise(events, submitted_at) if start else None
    used = round(max(0.0, (end - start.ts).total_seconds()), 3) if end else None
    return {
        "tiempo_limite_s": limit,
        "tiempo_usado_s": used,
        "fraccion_tiempo_usado": round(used / limit, 3) if used is not None and limit else None,
        "entrega_automatica": any(e.kind == "time_expired" for e in events),
    }


def interaction_metrics(
    events: Sequence[InteractionEvent], *, submitted_at: datetime | None = None
) -> InteractionMetrics:
    """`submitted_at`: instante de la entrega manual (no queda en el log); solo afecta al tiempo."""
    count = {k: sum(e.kind == k for e in events) for k in ("prompt", "suggestion", "accept", "reject", "run_tests", "explore")}
    pasted = sum(int(e.payload.get("chars", 0)) for e in events if e.kind == "accept")
    written = sum(int(e.payload.get("inserted", 0)) for e in events if e.kind == "edit")
    decided = count["accept"] + count["reject"]
    return InteractionMetrics(
        prompts=count["prompt"],
        sugerencias=count["suggestion"],
        aceptadas=count["accept"],
        rechazadas=count["reject"],
        ejecuciones_tests=count["run_tests"],
        exploraciones=count["explore"],
        proporcion_codigo_ia=round(pasted / (pasted + written), 3) if pasted + written else None,
        aceptaciones_verificadas=sum(
            _verified(events, i) for i, e in enumerate(events) if e.kind == "accept"
        ),
        tasa_aceptacion=round(count["accept"] / decided, 3) if decided else None,
        respuestas_asistente_vacias=sum(
            e.kind == "suggestion" and not str(e.payload.get("text", "")).strip() for e in events
        ),
        **_time_metrics(events, submitted_at),
    )
