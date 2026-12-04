"""Máquina de estados determinista de una sesión de evaluación.

El orquestador no es un LLM: solo permite transiciones válidas en un orden fijo,
lo que hace el flujo reproducible y auditable.
"""

from enum import StrEnum


class Phase(StrEnum):
    INTAKE = "intake"            # llega el CV crudo
    ANONYMIZED = "anonymized"    # Desesgador + A1: perfil neutro, demografía a la bóveda
    PLANNED = "planned"          # A2: plan de evaluación
    CODING = "coding"            # candidato resuelve el ejercicio con A3
    INTERVIEW = "interview"      # A4: diálogo GraphRAG
    JUDGED = "judged"            # A5: S1, S2, S3
    FUSED = "fused"              # fusión AHP: puntaje final


TRANSITIONS: dict[Phase, Phase] = {
    Phase.INTAKE: Phase.ANONYMIZED,
    Phase.ANONYMIZED: Phase.PLANNED,
    Phase.PLANNED: Phase.CODING,
    Phase.CODING: Phase.INTERVIEW,
    Phase.INTERVIEW: Phase.JUDGED,
    Phase.JUDGED: Phase.FUSED,
}


class InvalidTransition(Exception):
    pass


def advance(current: Phase, target: Phase) -> Phase:
    """Avanza a `target` solo si es la fase siguiente de `current`."""
    if TRANSITIONS.get(current) != target:
        raise InvalidTransition(f"No se puede pasar de {current} a {target}")
    return target
