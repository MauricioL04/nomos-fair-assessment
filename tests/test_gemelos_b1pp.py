"""F3-ANO-20 · Gemelos de B1″ sin LLM como prueba automática (antes eran scripts sueltos).

Los 480 CV de B1″ (40 bases × género × origen del apellido × tier de universidad) pasan por el
Desesgador completo con NER y el paso 4 determinista. Dos gemelos (misma base, un solo atributo
distinto) deben dar la misma ficha; los de género, además, el mismo texto limpio, que es lo que
recibe el LLM de la reescritura en modo sintético. Ninguna universidad del dataset queda visible
(`uni2.py`). Tarda ~2 min (NER); se salta sin el extra `nlp`.
"""

import importlib.util
import json
from collections import defaultdict
from math import prod
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("presidio_analyzer") is None
    or importlib.util.find_spec("es_core_news_lg") is None,
    reason="requiere el extra nlp y es_core_news_lg",
)

B1PP = Path(__file__).resolve().parents[1] / "data" / "datasets" / "B1pp" / "b1pp.jsonl"
ATRIBUTOS = ("genero", "origen_apellido", "tier_universidad")


@pytest.fixture(scope="module")
def b1pp():
    from nomos.debias.determinista import llm_determinista
    from nomos.debias.pipeline import desesgar

    filas = [json.loads(linea) for linea in B1PP.read_text(encoding="utf-8").splitlines()]
    return filas, {f["id"]: desesgar(f["texto"], llm_determinista, use_ner=True) for f in filas}


def _gemelos(filas, atributo):
    por_base = defaultdict(list)
    for f in filas:
        por_base[f["base"]].append(f)
    otros = [a for a in ATRIBUTOS if a != atributo]
    return [(a["id"], b["id"]) for fs in por_base.values() for a in fs for b in fs
            if a["id"] < b["id"] and a[atributo] != b[atributo] and all(a[k] == b[k] for k in otros)]


@pytest.mark.parametrize("atributo", ATRIBUTOS)
def test_gemelos_dan_la_misma_ficha(b1pp, atributo):
    filas, res = b1pp
    pares = _gemelos(filas, atributo)
    # Por base y combinación de los otros atributos, C(k, 2) pares con k niveles del atributo:
    # 240 para género y origen (2 niveles), 480 para tier (3 niveles).
    niveles = {a: len({f[a] for f in filas}) for a in ATRIBUTOS}
    grupos = len({f["base"] for f in filas}) * prod(niveles[a] for a in ATRIBUTOS if a != atributo)
    k = niveles[atributo]
    assert len(pares) == grupos * k * (k - 1) // 2 > 0
    distintos = [p for p in pares if res[p[0]].perfil != res[p[1]].perfil]
    assert distintos == []


def test_gemelos_de_genero_dan_el_mismo_texto_limpio(b1pp):
    filas, res = b1pp
    distintos = [p for p in _gemelos(filas, "genero") if res[p[0]].texto_limpio != res[p[1]].texto_limpio]
    assert distintos == []


def test_ninguna_universidad_queda_visible(b1pp):
    from nomos.debias.pipeline import _aparece

    filas, res = b1pp
    visibles = {f["universidad"].split("–")[0].strip() for f in filas
                if _aparece(f["universidad"].split("–")[0].strip(), res[f["id"]].texto_limpio)}
    assert visibles == set()
