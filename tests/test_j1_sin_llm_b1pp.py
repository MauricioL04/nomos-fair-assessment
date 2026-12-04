"""P1.12: sin --pagar no sale a la red; con --pagar el contador corta antes del tope."""

import json

import httpx2
import pytest

from experiments import j1_sin_llm_b1pp as j1
from nomos.config import Settings
from nomos.llm.jev import JevClient
from nomos.validation.jev_control import PREGUNTAS_ADIVINADOR

RESPUESTA = {
    "model": "jev-1.13.0",
    "answers": {k: {"choice": "x", "probabilities": {}} for k in PREGUNTAS_ADIVINADOR},
    "usage": {"input_tokens": 600_000, "output_tokens": 400_000},  # 1 M tokens por llamada
}


def _cliente(tmp_path, transporte):
    s = Settings(llm_log_path=str(tmp_path / "log.jsonl"), llm_cache_dir=str(tmp_path / "cache"),
                 typesafe_api_key="falsa", model_leak_detector="jev-1.13.0")
    return JevClient(s, transport=transporte)


def _decidir(cliente, estado):
    return cliente.decide(role="leak_detector", model="jev-1.13.0", state=estado,
                          questions=PREGUNTAS_ADIVINADOR)


def test_por_defecto_no_sale_a_la_red(tmp_path):
    args = j1.argumentos([])
    assert not args.pagar
    with pytest.raises(j1.SinRed):
        _decidir(_cliente(tmp_path, j1.transporte(args)), {"perfil": "sin caché"})


def test_pagar_exige_tope():
    with pytest.raises(SystemExit):
        j1.argumentos(["--pagar"])


def test_contador_suma_y_corta_antes_del_tope(tmp_path):
    llamadas = []

    def red(request):
        llamadas.append(request)
        return httpx2.Response(200, json=RESPUESTA)

    gasto = j1.Gasto(tope_usd=0.10, usd_millon=0.042, interno=httpx2.MockTransport(red))
    cliente = _cliente(tmp_path, gasto)
    _decidir(cliente, {"n": 1})
    _decidir(cliente, {"n": 1})  # misma consulta: sale de la caché, no se paga
    _decidir(cliente, {"n": 2})
    assert gasto.pagadas == 2 and len(llamadas) == 2
    assert gasto.usd == pytest.approx(0.084)
    with pytest.raises(j1.SinRed):  # la tercera pasaría el tope (0.126 > 0.10)
        _decidir(cliente, {"n": 3})
    assert len(llamadas) == 2


def test_limite_de_consultas_pagadas(tmp_path):
    gasto = j1.Gasto(tope_usd=3, usd_millon=0.042, max_pagadas=1,
                     interno=httpx2.MockTransport(lambda r: httpx2.Response(200, json=RESPUESTA)))
    cliente = _cliente(tmp_path, gasto)
    _decidir(cliente, {"n": 1})
    with pytest.raises(j1.SinRed):
        _decidir(cliente, {"n": 2})


def test_sin_usage_no_se_puede_contar_y_corta(tmp_path):
    sin_usage = {k: v for k, v in RESPUESTA.items() if k != "usage"}
    gasto = j1.Gasto(tope_usd=3, usd_millon=0.042,
                     interno=httpx2.MockTransport(lambda r: httpx2.Response(200, json=sin_usage)))
    cliente = _cliente(tmp_path, gasto)
    _decidir(cliente, {"n": 1})  # ya pagada: se guarda en caché
    with pytest.raises(j1.SinRed):
        _decidir(cliente, {"n": 2})


def test_tope_se_respeta_antes_de_la_primera_llamada():
    llamadas = []
    gasto = j1.Gasto(tope_usd=0.01, usd_millon=0.042, interno=httpx2.MockTransport(
        lambda r: llamadas.append(r) or httpx2.Response(200, json=RESPUESTA)))
    grande = httpx2.Request("POST", "https://jev.example/v1", content=b"x" * 1_000_000)  # ≤ 1 M tokens
    with pytest.raises(j1.SinRed):
        gasto.handle_request(grande)
    assert llamadas == [] and gasto.usd == 0


def test_una_salida_mayor_que_la_prevista_sube_la_cota_de_las_siguientes(tmp_path):
    gasto = j1.Gasto(tope_usd=0.05, usd_millon=0.042,
                     interno=httpx2.MockTransport(lambda r: httpx2.Response(200, json=RESPUESTA)))
    cliente = _cliente(tmp_path, gasto)
    _decidir(cliente, {"n": 1})  # 0.042 USD: 400 000 tokens de salida, más que los previstos
    with pytest.raises(j1.SinRed):
        _decidir(cliente, {"n": 2})


@pytest.mark.parametrize("faltan, escribe", [(0, True), (3, False)])
def test_no_sobrescribe_la_salida_si_faltan_respuestas(tmp_path, faltan, escribe):
    salida = tmp_path / "r.json"
    reporte = {"j1_sin_llm": {"faltan_en_cache": faltan}, "j2_control_positivo": {"faltan_en_cache": 0}}
    assert j1.guardar(reporte, salida) is escribe
    assert salida.exists() is escribe
    if escribe:
        assert len(json.loads(salida.read_text(encoding="utf-8"))["commit"]) == 40


@pytest.mark.parametrize("max_tokens, llama", [(1_000_000, False), (100, True)])
def test_la_cota_usa_el_max_tokens_de_la_peticion(max_tokens, llama):
    llamadas = []
    gasto = j1.Gasto(tope_usd=0.01, usd_millon=0.042, interno=httpx2.MockTransport(
        lambda r: llamadas.append(r) or httpx2.Response(200, json={"usage": {"input_tokens": 10,
                                                                             "output_tokens": 10}})))
    pedido = httpx2.Request("POST", "https://jev.example/v1", json={"max_tokens": max_tokens})
    if llama:
        gasto.handle_request(pedido)
    else:
        with pytest.raises(j1.SinRed):
            gasto.handle_request(pedido)
    assert len(llamadas) == int(llama)
