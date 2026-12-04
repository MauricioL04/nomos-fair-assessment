"""Rúbrica de calidad de S1: métricas deterministas y juicio del LLM, sin tokens ni Docker."""

import json

import pytest

from nomos.agents.judge import QUALITY_ANCHORS, W_CALIDAD, W_TESTS, s1_breakdown
from nomos.config import EXERCISES_DIR
from nomos.orchestrator.demo import FakeLLM
from nomos.scoring.code_quality import analizar, puntaje

LIMPIO = '''
MAX_INTENTOS = 3


def total_en_centavos(pedidos):
    """Suma los montos de los pedidos pagados."""
    return sum(p["centavos"] for p in pedidos if p["estado"] == "paid")


def leer_pedidos(cliente):
    try:
        return cliente.get("/orders")
    except TimeoutError as error:
        raise RuntimeError("La API no respondió") from error
'''

# Misma funcionalidad, con malas prácticas.
SUCIO = '''
def f(x):
    t = 0
    for p in x:
        if p["estado"] == "paid":
            if p["centavos"] is not None:
                if p["centavos"] >= 0:
                    if True:
                        if p:
                            t = t + p["centavos"]
    print(t)
    return t
    print("fin")


def leer_pedidos(cliente):
    try:
        return cliente.get("/orders")
    except:
        pass
'''


def test_codigo_limpio_puntua_mejor_que_codigo_sucio():
    limpio, sucio = analizar(LIMPIO), analizar(SUCIO)
    assert puntaje(limpio) == 1.0
    assert puntaje(sucio) < 0.6
    assert sucio.excepts_silenciosos == 1
    assert sucio.prints == 2 and sucio.codigo_inalcanzable == 1
    assert sucio.anidamiento_excedido == 1
    assert sucio.nombres_de_una_letra == 1  # `t`; `p` es variable de bucle y `x` un parámetro


def test_except_desnudo_y_except_exception_pass():
    assert analizar("try:\n    y = 1\nexcept:\n    pass\n").excepts_silenciosos == 1
    assert analizar("try:\n    y = 1\nexcept Exception:\n    pass\n").excepts_silenciosos == 1
    # Atrapar una excepción concreta y actuar no es silenciar.
    assert analizar("try:\n    y = 1\nexcept ValueError:\n    y = 0\n").excepts_silenciosos == 0


def test_codigo_que_no_parsea_tiene_calidad_cero():
    assert puntaje(analizar("def roto(:\n")) == 0.0


def test_variables_de_bucle_no_cuentan_como_nombres_cortos():
    code = "for x in range(3):\n    pass\nys = [y for y in range(3)]\n"
    assert analizar(code).nombres_de_una_letra == 0


def test_elif_no_suma_anidamiento():
    code = "def g(v):\n" + "".join(
        f"    {'if' if n == 0 else 'elif'} v == {n}:\n        return {n}\n" for n in range(8)
    )
    assert analizar(code).max_anidamiento == 1


@pytest.mark.parametrize("ejercicio", ["EJ-001", "EJ-002", "EJ-003"])
def test_las_referencias_tienen_calidad_determinista_alta(ejercicio):
    code = (EXERCISES_DIR / ejercicio / "reference_solution.py").read_text(encoding="utf-8")
    assert puntaje(analizar(code)) >= 0.9


def test_s1_combina_tests_y_calidad():
    ej = EXERCISES_DIR / "EJ-001"
    ref = (ej / "reference_solution.py").read_text(encoding="utf-8")
    llm = FakeLLM(level=3)
    d = s1_breakdown(ref, ej, use_docker=False, llm=llm, model="falso", session_id="s")
    assert d["tasa_tests"] == 1.0
    assert d["niveles_calidad"] == dict.fromkeys(QUALITY_ANCHORS, 3)
    assert d["s1"] == pytest.approx(W_TESTS + W_CALIDAD * 1.0)
    # El juez recibe solo el código y las anclas de calidad.
    enviado = json.loads(llm.calls[0]["messages"][-1]["content"])
    assert set(enviado) == {"codigo", "anclas"}


def test_la_calidad_no_compensa_no_resolver():
    ej = EXERCISES_DIR / "EJ-001"
    starter = (ej / "starter.py").read_text(encoding="utf-8")
    d = s1_breakdown(starter, ej, use_docker=False, llm=FakeLLM(level=3), model="falso")
    assert d["tasa_tests"] == 0.0 and d["calidad"] == 1.0
    assert d["s1"] == 0.0


class _JuezInvalido:
    def chat(self, **kwargs):
        return json.dumps({"scores": dict.fromkeys(QUALITY_ANCHORS, 4)})


def test_niveles_invalidos_del_juez_son_error():
    ej = EXERCISES_DIR / "EJ-001"
    ref = (ej / "reference_solution.py").read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="calidad"):
        s1_breakdown(ref, ej, use_docker=False, llm=_JuezInvalido(), model="falso")
