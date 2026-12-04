"""Las barreras de información se verifican en cada corrida de tests, no por convención."""

import pytest

from nomos.orchestrator.phases import InvalidTransition, Phase, advance
from nomos.orchestrator.state import (
    IDENTITY_FIELDS,
    READABLE_FIELDS,
    Agent,
    Demographics,
    SessionState,
    Signals,
    view_for,
)


def _estado_completo() -> SessionState:
    return SessionState(
        session_id="s-1",
        raw_cv="María Quispe, egresada de la UNI",
        demographics=Demographics(gender="F", surname_origin="andino", university="UNI"),
        signals=Signals(s1=0.8, s2=0.6, s3=0.7),
        final_score=0.7,
    )


@pytest.mark.parametrize("agent", [Agent.JUDGE, Agent.FUSION])
def test_juez_y_fusion_no_ven_identidad(agent):
    view = view_for(agent, _estado_completo())
    assert IDENTITY_FIELDS.isdisjoint(view)
    assert "María" not in str(view)


@pytest.mark.parametrize("agent", [a for a in Agent if a not in {Agent.ANONYMIZER, Agent.FAIRNESS_MONITOR}])
def test_solo_anonimizador_y_monitor_ven_datos_personales(agent):
    assert {"raw_cv", "demographics"}.isdisjoint(READABLE_FIELDS[agent])


def test_planificador_no_ve_cv_crudo():
    view = view_for(Agent.PLANNER, _estado_completo())
    assert "raw_cv" not in view and "demographics" not in view


def test_todos_los_agentes_tienen_vista():
    assert set(READABLE_FIELDS) == set(Agent)


def test_campos_de_las_vistas_existen_en_el_estado():
    for fields in READABLE_FIELDS.values():
        assert fields <= set(SessionState.model_fields)


def test_solo_integridad_lee_telemetria_y_no_ve_identidad():
    for agent in Agent:
        vista = view_for(agent, _estado_completo())
        assert ("integridad" in vista) == (agent is Agent.INTEGRITY)
    vista = view_for(Agent.INTEGRITY, _estado_completo())
    assert IDENTITY_FIELDS.isdisjoint(vista)
    assert set(vista) == {"session_id", "exercise_id", "artifact", "transcript", "integridad"}


def test_fases_en_orden():
    assert advance(Phase.INTAKE, Phase.ANONYMIZED) == Phase.ANONYMIZED
    with pytest.raises(InvalidTransition):
        advance(Phase.INTAKE, Phase.JUDGED)  # no se puede saltar al juez
