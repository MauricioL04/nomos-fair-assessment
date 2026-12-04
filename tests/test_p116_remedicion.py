"""P1.16: contraste tier 1 vs 3 en el IC del AUC y conteo de gemelos con ficha distinta."""

from itertools import product

from experiments.auc_ic_j1 import auc_con_ic
from experiments.p116_remedicion import gemelos_distintos

GEN, ORI, TIER = ("femenino", "masculino"), ("andino", "no_andino"), ("tier_1", "tier_2", "tier_3")


def _perfiles(bases=4, ficha=lambda b, g, o, t: {"x": b}):
    out = []
    for b, g, o, t in product(range(bases), GEN, ORI, TIER):
        p1 = 0.9 if t == "tier_1" else 0.1  # Jev separa tier 1 de los demás
        out.append({
            "id": f"j1-llm-B1PP-{b}-{g[0]}-{o[0]}-{t[-1]}",
            "etiquetas": {"genero": g, "origen_apellido": o, "tier_universidad": t},
            "perfil": ficha(b, g, o, t),
            "respuesta": {
                "genero": {"probabilities": {"femenino": 0.5}},
                "origen_apellido": {"probabilities": {"andino": 0.5}},
                "tier_universidad": {"probabilities": {"tier_1": p1}},
            },
        })
    return out


def test_auc_con_ic_incluye_tier_1_vs_3():
    r = auc_con_ic(_perfiles())
    assert r["tier_1_vs_3"]["auc"] == 1.0
    assert r["tier_1_vs_3"]["n_filas"] == 4 * 4 * 2
    assert r["genero"]["auc"] == 0.5


def test_gemelos_identicos_no_cuentan():
    assert gemelos_distintos(_perfiles()) == {
        "genero": {"pares": 4 * 2 * 3, "distintos": 0},
        "origen_apellido": {"pares": 4 * 2 * 3, "distintos": 0},
        "tier_universidad": {"pares": 4 * 4 * 3, "distintos": 0},
    }


def test_gemelos_de_genero_con_ficha_distinta():
    r = gemelos_distintos(_perfiles(ficha=lambda b, g, o, t: {"x": b, "g": g}))
    assert r["genero"]["distintos"] == 4 * 2 * 3
    assert r["origen_apellido"]["distintos"] == 0
    assert r["tier_universidad"]["distintos"] == 0


def test_marca_el_clasificador_constante():
    from experiments.p116_remedicion import jev_constante

    r = jev_constante(_perfiles())
    assert r["genero"] is True and r["tier_1_vs_3"] is False
