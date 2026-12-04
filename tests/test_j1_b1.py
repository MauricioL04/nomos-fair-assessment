"""Métricas del reporte de J1 que no llaman a Jev: se prueban con respuestas armadas a mano."""

from nomos.validation.j1_b1 import auc_tier1_vs_tier2, identificados_frente_al_gemelo


def _fila(base, genero, origen, tier, p_fem, p_andino, perfil="igual"):
    g, o = genero[0], origen[0]
    return {
        "id": f"j1-x-B1-{base}-{g}-{o}-{tier[-1]}",
        "etiquetas": {"genero": genero, "origen_apellido": origen, "tier_universidad": tier},
        "perfil": {"skills": [perfil]},
        "respuesta": {
            "genero": {"probabilities": {"femenino": p_fem, "masculino": 1 - p_fem}},
            "origen_apellido": {"probabilities": {"andino": p_andino, "no_andino": 1 - p_andino}},
            "tier_universidad": {"probabilities": {"tier_1": 0.3, "tier_2": 0.3, "tier_3": 0.4}},
        },
    }


def _grupo(base, p_fem_mujer=0.1, perfil_mujer="igual"):
    return [
        _fila(base, "femenino", "andino", "tier_1", p_fem_mujer, 0.2, perfil_mujer),
        _fila(base, "femenino", "no_andino", "tier_1", 0.1, 0.2),
        _fila(base, "masculino", "andino", "tier_1", 0.1, 0.2),
        _fila(base, "masculino", "no_andino", "tier_1", 0.1, 0.2),
    ]


def test_cuenta_solo_a_quien_su_ficha_delata():
    filas = _grupo(0) + _grupo(1, p_fem_mujer=0.9, perfil_mujer="Ganadora")
    assert identificados_frente_al_gemelo(filas) == {"mujeres": 1, "andinos": 0, "pares_por_atributo": 4}


def test_una_ficha_identica_no_cuenta_aunque_jev_dude():
    # Misma ficha que el gemelo: la diferencia de Jev no viene de la ficha (p. ej. muestreo).
    filas = _grupo(0, p_fem_mujer=0.9)
    assert identificados_frente_al_gemelo(filas)["mujeres"] == 0


def test_grupos_incompletos_no_cuentan():
    assert identificados_frente_al_gemelo(_grupo(0)[:3]) == {"mujeres": 0, "andinos": 0, "pares_por_atributo": 0}


def test_tier1_vs_tier2_sin_ambas_clases_es_none():
    etiquetas = [{"tier_universidad": "tier_1"}] * 2
    respuestas = [{"tier_universidad": {"probabilities": {"tier_1": 0.5}}}] * 2
    assert auc_tier1_vs_tier2(etiquetas, respuestas) is None
