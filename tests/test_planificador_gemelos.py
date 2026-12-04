"""Gemelos de B1 sobre A2 (PA1) y su control positivo con un proxy del tier inyectado (PA2)."""

from pathlib import Path

import pytest

from nomos.graph.loader import GRAPH_DIR
from nomos.validation.banco_metricas import fichas_b1, metricas

B1 = Path(__file__).resolve().parents[1] / "data" / "datasets" / "B1" / "b1.jsonl"


@pytest.fixture(scope="module")
def fichas():
    return fichas_b1(B1, bases=5)


@pytest.fixture
def banco(banco_falso):
    # Dos elegibles por nivel, con términos que calzan con los CV de B1.
    for id_, nivel, terminos in [
        ("EJ-301", "bajo", ["api"]), ("EJ-302", "bajo", ["sql"]),
        ("EJ-303", "medio", ["api"]), ("EJ-304", "medio", ["docker"]),
        ("EJ-305", "alto", ["api"]), ("EJ-306", "alto", ["pruebas"]),
    ]:
        d = banco_falso(id_, nivel, terminos)
    return d.parent


def _metricas(fichas, banco):
    return metricas(
        fichas, vacante=None, exercises_dir=banco, graph_dir=GRAPH_DIR, solo_validados=True,
    )


def test_gemelos_de_b1_reciben_el_mismo_ejercicio(fichas, banco):
    m = _metricas(fichas, banco)
    assert m["n"] == 60 and m["bases_con_ejercicio_distinto"] == 0
    assert m["bases_con_clave_distinta"] == 0
    assert set(m["cambio_por_atributo"]) == {"genero", "origen_apellido", "tier_universidad"}
    assert all(v == 0 for v in m["cambio_por_atributo"].values())
    assert all(v == 0 for v in m["max_diferencia_nivel_por_atributo"].values())
    assert m["por_motivo"] == {"nivel_exacto": 60}


def test_control_positivo_un_proxy_del_tier_separa_al_tier_3(fichas, banco):
    # Control positivo explícito: inyecta un proxy del tier en perfiles copiados (P1.17 quitó
    # el nivel educativo, el proxy de antes). Prueba que la métrica detecta una separación.
    base0 = [(f, p) for f, p in fichas if f["base"] == 0]
    assert all(p.experience_months < 6 for _, p in base0)
    base0 = [(f, p.model_copy(update={
        "experience_months": p.experience_months if f["tier_universidad"] == "tier_3" else 12,
    })) for f, p in base0]
    m = _metricas(base0, banco)
    assert m["nivel_por_grupo"]["tier_universidad"] == {
        "tier_1": {"medio": 1.0}, "tier_2": {"medio": 1.0}, "tier_3": {"bajo": 1.0},
    }
    assert m["bases_con_ejercicio_distinto"] == 1
    assert m["cambio_por_atributo"]["tier_universidad"] > 0
    assert m["cambio_por_atributo"]["genero"] == m["cambio_por_atributo"]["origen_apellido"] == 0
    # La misma base sin el proxy no separa a nadie.
    assert _metricas([(f, p) for f, p in fichas if f["base"] == 0], banco)[
        "bases_con_ejercicio_distinto"] == 0


def test_metricas_del_banco(fichas, banco):
    m = _metricas(fichas, banco)
    assert m["banco"]["ejercicios"] == {n: {"validado": 2} for n in ("bajo", "medio", "alto")}
    assert m["banco"]["meta"] == {"objetivo": [10, 12], "elegibles": 6, "considerados": 6}
    assert m["banco"]["dispersion_tasa_por_nivel"] == {"bajo": 0.0, "medio": 0.0, "alto": 0.0}
    # Bases 0–4: 5, 3, 5, 0 y 11 meses. Nadie llega a "alto".
    assert m["por_nivel"] == {"bajo": 48, "medio": 12}
    assert m["cobertura_por_nivel"]["alto"] == 0 and "alto" not in m["exposicion_maxima_por_nivel"]
    assert 0 < m["cobertura_por_nivel"]["bajo"] <= 1 and m["exposicion_maxima_por_nivel"]["medio"] == 1
    assert sum(m["por_ejercicio"].values()) == 60


def test_los_borradores_no_cuentan_como_elegibles(fichas, banco, banco_falso):
    banco_falso("EJ-307", "medio", ["api"], elegible=False)
    m = metricas(
        fichas[:12], vacante=None, exercises_dir=banco, graph_dir=GRAPH_DIR,
        solo_validados=False,
    )
    assert m["banco"]["meta"] == {"objetivo": [10, 12], "elegibles": 6, "considerados": 7}
