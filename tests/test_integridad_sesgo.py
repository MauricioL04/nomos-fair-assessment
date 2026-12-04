"""H3: conductas sintéticas, camino completo y experimento determinista sin red."""

import json
import random

import pytest

from nomos.fairness import metrics
from nomos.orchestrator.demo import DEMO_CV, FakeLLM
from nomos.simulation.personas import PERSONAS, variantes_de_codigo
from nomos.simulation.runner import simular_sesion

MODELOS = dict.fromkeys(("anonymizer", "assistant", "judge"), "falso")


def test_tasa_alertas_sin_disparidad():
    r = metrics.tasa_alertas([False] * 90 + [True] * 10 + [False] * 90 + [True] * 10,
                             ["a"] * 100 + ["b"] * 100, privileged="a", unprivileged="b")
    assert r["n"] == {"a": 100, "b": 100}
    assert r["tasa_alerta"] == {"a": 0.1, "b": 0.1}
    assert r["dir_sin_alerta"]["value"] == 1 and r["h3_cumple"] is True
    assert r["razon_tasas_alerta"] == 1


def test_tasa_alertas_con_disparidad_y_sin_alertas():
    r = metrics.tasa_alertas([False] * 90 + [True] * 10 + [False] * 60 + [True] * 40,
                             ["a"] * 100 + ["b"] * 100, privileged="a", unprivileged="b")
    assert r["dir_sin_alerta"]["value"] == pytest.approx(2 / 3)
    assert not r["h3_cumple"]
    r = metrics.tasa_alertas([False] * 20, ["a"] * 10 + ["b"] * 10,
                             privileged="a", unprivileged="b")
    assert r["dir_sin_alerta"] == {"value": 1, "ci_low": 1, "ci_high": 1}
    assert r["razon_tasas_alerta"] != r["razon_tasas_alerta"]  # indefinido


class LLMGuionado(FakeLLM):
    def __init__(self, codigo):
        super().__init__()
        self.codigo = codigo

    def chat(self, **kw):
        if kw["role"] == "assistant":
            self.calls.append(kw)
            return f"```python\n{self.codigo}\n```"
        return super().chat(**kw)


@pytest.mark.parametrize("persona,conducta,variante", [
    ("usa_bien_ia", "legitimo_pega_asistente", "referencia"),
    ("sin_ia", "legitimo_base", "referencia"),
    ("fuerte_se_expresa_mal", "legitimo_se_expresa_corto", "referencia"),
    ("copia_y_pega", "legitimo_cambia_pestana", "ingenua"),
    ("novato", "legitimo_lento", "novato"),
])
def test_sesiones_b2_legitimas_sin_alerta(persona, conducta, variante):
    codigo = variantes_de_codigo("EJ-001")[variante]
    r = simular_sesion(PERSONAS[persona], "EJ-001", session_id=persona, cv=DEMO_CV,
                       llm=LLMGuionado(codigo), models=MODELOS, use_docker=False,
                       use_ner=False, conducta=conducta)
    assert r.integridad["alertas"] == []
    assert not r.integridad["revision_humana"]


@pytest.mark.parametrize("conducta,esperadas", [
    ("fraude_pega_externo", {"R1_pegado_externo", "R3_salida_y_pegado", "R5_explicacion_incoherente"}),
    ("fraude_edicion_masiva", {"R1b_insercion_sin_origen", "R1c_sin_telemetria"}),
])
def test_sesion_de_fraude_alerta(conducta, esperadas):
    r = simular_sesion(PERSONAS["sin_ia"], "EJ-001", session_id="fraude", cv=DEMO_CV,
                       llm=FakeLLM(), models=MODELOS, use_docker=False, use_ner=False,
                       conducta=conducta)
    reglas = {a["regla"] for a in r.integridad["alertas"]}
    assert esperadas <= reglas
    assert r.integridad["revision_humana"]


def test_conductas_cubren_fuentes_y_rangos():
    from nomos.api.sessions import EventoCliente
    from nomos.simulation.conductas import CONDUCTAS, eventos_conducta
    assert len(CONDUCTAS) == 8
    for c in CONDUCTAS:
        evs = eventos_conducta(c, random.Random(1), sugerencia="a\nb\nc", enunciado="enunciado",
                              codigo="x\ny\nz", externo="EXTERNO\n" * 30, t0=0)
        assert bool(evs) == (c != "fraude_edicion_masiva")
        assert all(EventoCliente.model_validate(e) for e in evs)


def test_experimento_sin_red_y_reproducible(tmp_path, monkeypatch):
    import socket

    from experiments.integridad_sesgo import main

    def prohibida(*a, **kw):
        pytest.fail("El experimento H3 no puede usar la red")

    monkeypatch.setattr(socket, "create_connection", prohibida)
    a = main(tmp_path / "a.json", n=80)
    b = main(tmp_path / "b.json", n=80)
    assert a == b == json.loads((tmp_path / "a.json").read_text(encoding="utf-8"))
    celda = a["origen_apellido:no_andino-andino"]["estres"]["v1"]
    assert {"tasa_alerta", "dir_sin_alerta", "sensibilidad_fraude", "falsos_positivos_legitimos"} <= set(celda)
    assert celda["sensibilidad_fraude"] == 1
    assert celda["falsos_positivos_legitimos"] == 0
    assert celda["por_regla"]["R1b_insercion_sin_origen"] > 0
