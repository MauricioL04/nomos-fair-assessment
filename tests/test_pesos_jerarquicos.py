import json

import pytest

from nomos.agents import judge
from nomos.config import EXERCISES_DIR
from nomos.orchestrator.demo import DEMO_ANSWERS, DEMO_CV, FakeLLM, demo_events
from nomos.orchestrator.session import run_session


class JuezDesigual(FakeLLM):
    def chat(self, **kwargs):
        if kwargs["role"] != "judge":
            return super().chat(**kwargs)
        user = kwargs["messages"][-1]["content"]
        data = json.loads(user)
        criteria = list(data["anclas"]) if isinstance(data, dict) else list(judge.S2_CRITERIA)
        scores = dict.fromkeys(criteria, 0)
        scores[criteria[0]] = 3
        return json.dumps({"scores": scores})


def test_jerarquia_se_aplica_del_juez_a_la_fusion(tmp_path):
    from nomos.scoring.weights import HierarchicalWeights

    weights = HierarchicalWeights(
        signals=(0.6, 0.2, 0.2), s1_components=(0.5, 0.5),
        quality={"legibilidad": 0.6, "mantenibilidad": 0.2, "manejo_de_errores": 0.2},
        s2={"direccion": 0.7, "deteccion": 0.1, "correccion": 0.1, "dependencia": 0.1},
        s3={"correccion_conceptual": 0.6, "claridad": 0.2, "profundidad": 0.2},
    )
    state = run_session(
        session_id="pesos", raw_cv=DEMO_CV,
        final_code=(EXERCISES_DIR / "EJ-001/reference_solution.py").read_text(encoding="utf-8"),
        events=demo_events(), answers=DEMO_ANSWERS, llm=JuezDesigual(),
        models={"anonymizer": "falso", "judge": "falso"}, weights=weights,
        use_docker=False, use_ner=False, runs_dir=tmp_path,
    )
    # Calidad determinista=1; juez=.6; calidad=.8; S1=.5+.5*.8=.9.
    assert state.signals.s1 == pytest.approx(0.9)
    assert state.signals.s2 == pytest.approx(0.7)
    assert state.signals.s3 == pytest.approx(0.6)
    assert state.final_score == pytest.approx(0.825)  # P1.26: (0.6·0.9 + 0.2·0.6) / 0.8
    record = json.loads((tmp_path / "sessions/pesos.json").read_text(encoding="utf-8"))
    assert record["pesos_jerarquicos"]["s2"]["direccion"] == 0.7


def test_jerarquia_persistida_al_retomar_y_sesiones_antiguas(tmp_path):
    from nomos.orchestrator.live import LiveSession
    from nomos.scoring.weights import HierarchicalWeights

    weights = HierarchicalWeights(signals=(0.6, 0.2, 0.2))
    kw = {"llm": FakeLLM(), "models": dict.fromkeys(("anonymizer", "assistant", "judge"), "falso"),
          "use_docker": False, "use_ner": False, "runs_dir": tmp_path}
    session = LiveSession("live-pesos", weights=weights, **kw)
    session.start(DEMO_CV)
    snap, vault = session.snapshot()
    restored = LiveSession.restore(snap, vault, **kw)
    assert restored.weights == weights
    restored.ask_assistant("¿Cómo pagino?")
    restored.reject_suggestion()  # una decisión sobre código: S2 aplica (P1.15)
    turn = restored.submit()
    while turn is not None:
        turn = restored.answer("Sigo el cursor opaco de la API hasta que llegue null.")
    state = restored.close()
    assert state.final_score == pytest.approx((.6 * state.signals.s1 + .2 * state.signals.s3) / .8)
    snap.pop("pesos_jerarquicos")
    assert LiveSession.restore(snap, vault, **kw).weights == HierarchicalWeights()


@pytest.mark.parametrize("change", [
    {"signals": (float("nan"), 0, 1)}, {"s1_components": (1.1, -0.1)},
    {"s2": {"direccion": 1}}, {"s3": {"correccion_conceptual": .5, "claridad": .5, "profundidad": .5}},
])
def test_jerarquia_rechaza_pesos_invalidos(change):
    from nomos.scoring.weights import HierarchicalWeights

    with pytest.raises(ValueError):
        HierarchicalWeights(**change)


def test_sesion_conserva_los_pesos_normalizados_al_iniciar(tmp_path):
    weights = [0.6, 0.2, 0.2]

    class CambiaEntrada(FakeLLM):
        def chat(self, **kwargs):
            weights[:] = [0.0, 0.0, 1.0]
            return super().chat(**kwargs)

    state = run_session(
        session_id="pesos-estables", raw_cv=DEMO_CV,
        final_code=(EXERCISES_DIR / "EJ-001/reference_solution.py").read_text(encoding="utf-8"),
        events=demo_events(), answers=DEMO_ANSWERS, llm=CambiaEntrada(),
        models={"anonymizer": "falso", "judge": "falso"}, weights=weights,
        use_docker=False, use_ner=False, runs_dir=tmp_path,
    )
    signals = state.signals
    assert state.final_score == pytest.approx((.6 * signals.s1 + .2 * signals.s3) / .8)
    record = json.loads((tmp_path / "sessions/pesos-estables.json").read_text(encoding="utf-8"))
    assert record["pesos"] == [0.6, 0.2, 0.2]
    assert record["pesos_jerarquicos"]["signals"] == [0.6, 0.2, 0.2]


def test_restore_rechaza_pesos_en_snapshot_y_argumento():
    from nomos.orchestrator.live import LiveSession
    from nomos.scoring.weights import HierarchicalWeights

    kw = {"llm": FakeLLM(), "models": {}, "runs_dir": None}
    snapshot, vault = LiveSession("conflicto-pesos", **kw).snapshot()
    with pytest.raises(ValueError, match="pesos.*snapshot.*weights"):
        LiveSession.restore(snapshot, vault, weights=HierarchicalWeights(), **kw)


def test_restore_sesion_antigua_respeta_pesos_explicitos():
    from nomos.orchestrator.live import LiveSession
    from nomos.scoring.weights import HierarchicalWeights

    kw = {"llm": FakeLLM(), "models": {}, "runs_dir": None}
    snapshot, vault = LiveSession("pesos-antiguos", **kw).snapshot()
    snapshot.pop("pesos_jerarquicos")
    weights = HierarchicalWeights(signals=(0.6, 0.2, 0.2))
    assert LiveSession.restore(snapshot, vault, weights=weights, **kw).weights == weights
