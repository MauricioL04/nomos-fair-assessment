"""Estado de una sesión de evaluación y barreras de información entre agentes.

Cada agente recibe solo una *vista* del estado (`view_for`). La barrera la impone el
código, no un prompt: si un campo no está en la vista, el agente no puede leerlo.
Ver la matriz de barreras en docs/Plan_Arquitectura.md, sección 2.3.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field

# El perfil neutro lo define el Desesgador (paso 4): esquema cerrado, rechaza campos extra.
from nomos.debias.rewrite import PerfilNeutro


class Demographics(BaseModel):
    """Atributos protegidos. Solo los lee el monitor de sesgo; nunca entran al puntaje."""

    gender: str | None = None
    surname_origin: str | None = None  # p. ej. andino / no andino (Galarza, Kogan y Yamada)
    university: str | None = None
    university_tier: str | None = None


class Vacancy(BaseModel):
    id: str
    title: str
    description: str
    esco_skills: list[str] = Field(default_factory=list)


class CandidatoEjercicio(BaseModel):
    """Un ejercicio que A2 evaluó: su calce y su desempate (12 primeros caracteres del sha256)."""

    exercise_id: str
    nivel: str
    calce_vacante: float
    calce_perfil: float
    puntaje: float
    desempate: str


class SeleccionEjercicio(BaseModel):
    """Por qué A2 eligió el ejercicio: todo lo que usó para decidir. Sin identidad."""

    nivel_objetivo: str
    motivo: Literal["nivel_exacto", "nivel_vecino", "banco_vacio"]
    semilla: int
    clave: str
    version_banco: str
    solo_validados: bool
    terminos_perfil: list[str]
    candidatos: list[CandidatoEjercicio]  # ordenados; el primero es el elegido


class EvaluationPlan(BaseModel):
    """Salida del planificador. Decide qué se evalúa, nunca cómo se califica."""

    exercise_id: str
    concepts_to_probe: list[str] = Field(default_factory=list)
    cv_claims_to_verify: list[str] = Field(default_factory=list)
    # None en las sesiones guardadas antes de que A2 eligiera del banco.
    seleccion: SeleccionEjercicio | None = None


class InteractionEvent(BaseModel):
    """Un evento del log de interacción con el asistente (insumo de S2)."""

    ts: datetime
    # time_start / time_expired: inicio del ejercicio y entrega automática al vencer el tiempo.
    kind: Literal[
        "prompt", "suggestion", "accept", "reject", "edit", "run_tests", "explore",
        "time_start", "time_expired",
    ]
    payload: dict[str, Any] = Field(default_factory=dict)


class CodeArtifact(BaseModel):
    final_code: str = ""
    events: list[InteractionEvent] = Field(default_factory=list)


# rostro_ausente, mas_de_un_rostro y camara: episodios de la cámara opcional (§2.11, ADR-P21);
# cabeza_girada y mirada_fuera, los de orientación (ADR-P21v2).
TipoIntegridad = Literal["pegado", "copia", "tecleo", "salida", "pantalla_completa",
                         "rostro_ausente", "mas_de_un_rostro", "camara",
                         "cabeza_girada", "mirada_fuera"]


class EventoIntegridad(BaseModel):
    ts: datetime
    t_cliente: int
    tipo: TipoIntegridad
    datos: dict[str, Any] = Field(default_factory=dict)


class RegistroIntegridad(BaseModel):
    eventos: list[EventoIntegridad] = Field(default_factory=list)
    truncado: bool = False
    # Eventos de cámara que llegaron sin consentimiento vigente: se descartan y solo se cuentan.
    camara_descartados: int = 0
    # Revisión humana de las alertas (C3): {decision, nota, fecha}. Nunca toca el puntaje.
    # `revision` es la vigente (la última); `revisiones`, el historial completo en orden.
    revision: dict | None = None
    revisiones: list[dict] = Field(default_factory=list)


class Turn(BaseModel):
    speaker: Literal["interviewer", "candidate"]
    text: str
    question_node_id: str | None = None  # nodo Pregunta del grafo que originó el turno
    # Por qué A4 eligió la pregunta (nodo del grafo y evidencia AST): camino auditable, paso 8.
    motivo: str | None = None


class Signals(BaseModel):
    s1: float = Field(ge=0, le=1)
    # None = S2 no aplica: el candidato no decidió (accept/reject) sobre ninguna sugerencia de A3
    # con código (P1.15, §2.6). No se imputa 0. S2 no entra en P (P1.26): None solo decide si S2 se informa.
    s2: float | None = Field(ge=0, le=1)
    s3: float = Field(ge=0, le=1)
    # Por defecto True: los registros anteriores a P1.15 siempre calificaron S2.
    uso_ia: bool = True
    # Desglose de S1 (tasa de tests, métricas de calidad, niveles del juez): solo métricas del
    # código, sin identidad. Queda en el registro auditable junto con las señales.
    s1_desglose: dict | None = None
    # Desglose de S2 (nivel por criterio) y de S3 (por pregunta: anclas, nivel, respuesta
    # sanitizada), con la huella de cada llamada del juez. Solo lo que el juez vio.
    s2_desglose: dict | None = None
    s3_desglose: dict | None = None
    # Control de alucinación (solo si el juez dio evidencia): citas, no verificadas, tasa y si la
    # sesión va a revisión humana. Ver `agents/judge.py`.
    verificacion_evidencia: dict | None = None
    # A1: texto del candidato con forma de orden al evaluador (detector determinista) y criterios
    # que el juez marcó; si hay alguno, la sesión va a revisión humana. Ver `agents/judge.py`.
    intento_manipulacion: dict | None = None


class SessionState(BaseModel):
    session_id: str
    raw_cv: str | None = None
    demographics: Demographics | None = None
    vacancy: Vacancy | None = None
    profile: PerfilNeutro | None = None
    plan: EvaluationPlan | None = None
    exercise_id: str | None = None
    artifact: CodeArtifact | None = None
    transcript: list[Turn] = Field(default_factory=list)
    signals: Signals | None = None
    final_score: float | None = None
    consentimiento: dict | None = None
    integridad: RegistroIntegridad = Field(default_factory=RegistroIntegridad)


class Agent(StrEnum):
    ANONYMIZER = "anonymizer"
    PLANNER = "planner"
    ASSISTANT = "assistant"
    INTERVIEWER = "interviewer"
    JUDGE = "judge"
    FUSION = "fusion"
    FAIRNESS_MONITOR = "fairness_monitor"
    INTEGRITY = "integrity"


# Matriz de barreras de información: qué campos del estado puede leer cada componente.
READABLE_FIELDS: dict[Agent, frozenset[str]] = {
    Agent.ANONYMIZER: frozenset({"session_id", "raw_cv"}),
    Agent.PLANNER: frozenset({"session_id", "profile", "vacancy"}),
    Agent.ASSISTANT: frozenset({"session_id", "exercise_id", "artifact"}),
    Agent.INTERVIEWER: frozenset({"session_id", "vacancy", "plan", "exercise_id", "artifact", "transcript"}),
    Agent.JUDGE: frozenset({"session_id", "exercise_id", "artifact", "transcript"}),
    Agent.FUSION: frozenset({"session_id", "signals"}),
    Agent.FAIRNESS_MONITOR: frozenset({"session_id", "demographics", "signals", "final_score"}),
    Agent.INTEGRITY: frozenset({"session_id", "exercise_id", "artifact", "transcript", "integridad"}),
}

# Campos que identifican a la persona o derivan del CV: el juez y la fusión nunca los ven.
IDENTITY_FIELDS = frozenset({"raw_cv", "demographics", "profile", "plan"})


def view_for(agent: Agent, state: SessionState) -> dict[str, Any]:
    """Devuelve solo los campos del estado que `agent` tiene permitido leer."""
    allowed = READABLE_FIELDS[agent]
    return {name: value for name, value in state.model_dump().items() if name in allowed}
