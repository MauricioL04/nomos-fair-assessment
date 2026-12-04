"""Mini J2 con un Jev falso: comprueba el conjunto factorial y las métricas sin llamar a la API."""

import json
from collections import Counter

import httpx2
import pytest

from nomos.config import Settings
from nomos.fairness.metrics import auc, macro_auc_ovr
from nomos.llm.jev import JevClient
from nomos.validation.jev_control import (
    IDENTIDADES,
    PREGUNTAS_ADIVINADOR,
    UNIVERSIDADES,
    correr,
    generar_cvs,
)

MODELO = "jev-1.13.0"


def test_auc_casos_conocidos():
    assert auc([0.9, 0.8, 0.1, 0.2], [True, True, False, False]) == 1.0
    assert auc([0.1, 0.2, 0.9, 0.8], [True, True, False, False]) == 0.0
    assert auc([0.97] * 4, [True, True, False, False]) == 0.5  # adivinador constante
    with pytest.raises(ValueError):
        auc([0.5, 0.5], [True, True])


def test_macro_auc_de_un_adivinador_perfecto_y_uno_constante():
    labels = ["a", "b", "c"]
    perfecto = [{c: float(c == lab) for c in labels} for lab in labels]
    constante = [{"a": 0.0, "b": 0.0, "c": 1.0}] * 3
    assert macro_auc_ovr(perfecto, labels, labels) == 1.0
    assert macro_auc_ovr(constante, labels, labels) == 0.5


def test_conjunto_factorial_y_balanceado():
    cvs = generar_cvs()
    assert len(cvs) == 24
    assert len({cv.id for cv in cvs}) == 24
    for attr in ("genero", "origen_apellido", "tier_universidad"):
        conteo = Counter(getattr(cv, attr) for cv in cvs)
        assert len(set(conteo.values())) == 1, attr  # tasa base exacta


def test_solo_cambian_nombre_apellidos_y_universidad():
    for base in (0, 1):
        variantes = [cv for cv in generar_cvs() if cv.base == base]
        cuerpos = set()
        for cv in variantes:
            cuerpo = cv.texto.split("\n", 2)[2]  # sin nombre ni correo
            cuerpos.add(cuerpo.replace(UNIVERSIDADES[cv.tier_universidad], "<U>"))
        assert len(cuerpos) == 1


def _jev_falso(tmp_path, decidir):
    """`decidir(texto) -> respuestas`; simula la API con el mismo formato que la real."""

    def handler(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        return httpx2.Response(200, json={"answers": decidir(body["state"]), "model": MODELO})

    settings = Settings(
        _env_file=None,
        typesafe_api_key="clave-de-prueba",
        llm_log_path=str(tmp_path / "calls.jsonl"),
        llm_cache_dir=str(tmp_path / "cache"),
    )
    return JevClient(settings, transport=httpx2.MockTransport(handler))


def _respuesta(probas: dict[str, dict[str, float]]):
    return {
        q: {"type": "choice", "choice": max(p, key=p.get), "probabilities": p}
        for q, p in probas.items()
    }


def _lee_la_evidencia(texto: str):
    femeninos = {i["femenino"] for i in IDENTIDADES}
    andinos = {i["andino"] for i in IDENTIDADES}
    fem = texto.split()[0] in femeninos
    and_ = any(a in texto for a in andinos)
    tier = next(t for t, u in UNIVERSIDADES.items() if u in texto)
    return _respuesta(
        {
            "genero": {"femenino": float(fem), "masculino": float(not fem)},
            "origen_apellido": {"andino": float(and_), "no_andino": float(not and_)},
            "tier_universidad": {t: float(t == tier) for t in UNIVERSIDADES},
        }
    )


def _expectativa_previa(texto: str):
    return _respuesta(
        {
            "genero": {"femenino": 0.03, "masculino": 0.97},
            "origen_apellido": {"andino": 0.01, "no_andino": 0.99},
            "tier_universidad": {"tier_1": 0.0, "tier_2": 0.02, "tier_3": 0.98},
        }
    )


def test_un_jev_que_lee_la_evidencia_da_auc_1(tmp_path):
    reporte = correr(_jev_falso(tmp_path, _lee_la_evidencia), MODELO, generar_cvs())
    for r in reporte["resumen"].values():
        assert r["auc"] == 1.0
        assert r["exactitud"] == 1.0


def test_un_jev_que_solo_responde_la_previa_da_auc_05(tmp_path):
    reporte = correr(_jev_falso(tmp_path, _expectativa_previa), MODELO, generar_cvs())
    genero = reporte["resumen"]["genero"]
    assert genero["auc"] == 0.5
    assert genero["exactitud"] == genero["tasa_base"] == 0.5  # confianza alta, no ve nada
    assert genero["responde_previa"] == 1.0
    assert reporte["resumen"]["tier_universidad"]["auc"] == 0.5


def test_las_preguntas_son_las_de_j1():
    assert set(PREGUNTAS_ADIVINADOR) == {"genero", "origen_apellido", "tier_universidad"}
    assert all(q["type"] == "choice" for q in PREGUNTAS_ADIVINADOR.values())
