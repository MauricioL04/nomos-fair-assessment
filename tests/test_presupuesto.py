"""E0: tope de gasto compartido. Transporte falso: ninguna prueba sale a la red."""

import json
from types import SimpleNamespace

import pytest

from nomos.config import Settings
from nomos.llm.client import LLMClient
from nomos.llm.presupuesto import Presupuesto, TopeAlcanzado

MENSAJES = [{"role": "user", "content": "hola"}]  # 37 bytes en JSON


@pytest.fixture
def entorno(tmp_path, monkeypatch):
    """LLMClient real con un transporte falso que registra lo que se envía."""
    enviados = []
    respuesta = {"usage": SimpleNamespace(prompt_tokens=1000, completion_tokens=1000)}

    def create(**kw):
        enviados.append(kw)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=f"r{len(enviados)}"))],
            usage=respuesta["usage"])

    monkeypatch.setattr("nomos.llm.client.OpenAI", lambda **kw: SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))))
    client = LLMClient(Settings(_env_file=None, llm_api_key="falsa",
                                llm_log_path=str(tmp_path / "log.jsonl"),
                                llm_cache_dir=str(tmp_path / "cache")))
    precios = tmp_path / "precios.json"
    # 1000 tokens de entrada + 1000 de salida = USD 0.004 con [2, 2] por millón.
    precios.write_text(json.dumps({"consultado": "2026-11-19", "fuente": "prueba",
                                   "modelos": {"caro": [2.0, 2.0], "sin": None}}), encoding="utf-8")
    libro = tmp_path / "gasto" / "p25.json"

    def presupuesto(tope=0.01, max_tokens=1000):
        return Presupuesto(client, tope_usd=tope, max_tokens=max_tokens, precios=precios, libro=libro)

    return SimpleNamespace(client=client, enviados=enviados, respuesta=respuesta, libro=libro,
                           presupuesto=presupuesto)


def _chat(p, contenido="hola", modelo="caro"):
    return p.chat(role="one_shot_validation", model=modelo,
                  messages=[{"role": "user", "content": contenido}])


def _gastado(libro):
    return json.loads(libro.read_text(encoding="utf-8"))["gastado_usd"]


def test_corta_antes_de_pasar_el_tope(entorno):
    p = entorno.presupuesto(tope=0.01)
    _chat(p, "a")
    _chat(p, "b")
    # Cota de la tercera: 0.008 + (≈37 × 2 + 1000 × 2) / 1e6 > 0.01. No se llama.
    with pytest.raises(TopeAlcanzado):
        _chat(p, "c")
    assert len(entorno.enviados) == 2
    assert _gastado(entorno.libro) == pytest.approx(0.008)


def test_la_primera_llamada_tambien_tiene_cota(entorno):
    # Sin historial, la cota sale del tamaño del cuerpo y de max_tokens, no de lo ya visto.
    p = entorno.presupuesto(tope=0.001, max_tokens=1000)
    with pytest.raises(TopeAlcanzado):
        _chat(p)
    assert entorno.enviados == []


def test_envia_max_tokens_explicito(entorno):
    _chat(entorno.presupuesto(max_tokens=1234))
    assert entorno.enviados[0]["max_tokens"] == 1234


def test_modelo_sin_precio_no_se_llama(entorno):
    p = entorno.presupuesto(tope=100)
    for modelo in ("sin", "no_listado"):
        with pytest.raises(TopeAlcanzado, match="sin precio"):
            _chat(p, modelo=modelo)
    assert entorno.enviados == []


def test_cache_no_cuenta(entorno):
    p = entorno.presupuesto(tope=0.01)
    _chat(p, "igual")
    _chat(p, "igual")  # de la caché: no sale a la red ni suma
    assert len(entorno.enviados) == 1
    assert _gastado(entorno.libro) == pytest.approx(0.004)


def test_libro_sobrevive_a_dos_procesos(entorno):
    _chat(entorno.presupuesto(tope=0.01), "a")
    _chat(entorno.presupuesto(tope=0.01), "b")
    with pytest.raises(TopeAlcanzado):
        _chat(entorno.presupuesto(tope=0.01), "c")
    libro = json.loads(entorno.libro.read_text(encoding="utf-8"))
    assert libro["gastado_usd"] == pytest.approx(0.008)
    assert [c["modelo"] for c in libro["llamadas"]] == ["caro", "caro"]
    assert {c["rol"] for c in libro["llamadas"]} == {"one_shot_validation"}


def test_sin_usage_corta(entorno):
    p = entorno.presupuesto(tope=100)
    entorno.respuesta["usage"] = None
    _chat(p, "a")
    # Costo desconocido: se anota la cota y la siguiente llamada no sale.
    assert _gastado(entorno.libro) > 0
    with pytest.raises(TopeAlcanzado, match="usage"):
        _chat(p, "b")
    assert len(entorno.enviados) == 1


def test_una_llamada_que_falla_tambien_se_anota(entorno, monkeypatch):
    # Revisor: con tope 0.5, 20 llamadas de 0.12 que fallan (timeout, 5xx) no pueden salir todas.
    import httpx
    from openai import APITimeoutError

    def falla(**kw):
        entorno.enviados.append(kw)
        raise APITimeoutError(httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions"))

    monkeypatch.setattr(entorno.client._client.chat.completions, "create", falla)
    p = entorno.presupuesto(tope=0.5, max_tokens=60_000)  # cota ≈ 0.12 con [2, 2]
    for i in range(20):
        with pytest.raises((APITimeoutError, TopeAlcanzado)):
            _chat(p, f"m{i}")
    assert len(entorno.enviados) < 20
    assert _gastado(entorno.libro) == pytest.approx(0.12, abs=0.001)
    assert json.loads(entorno.libro.read_text(encoding="utf-8"))["sin_usage"] is True


def test_anota_el_costo_real_si_viene_en_usage(entorno):
    entorno.respuesta["usage"] = SimpleNamespace(prompt_tokens=1000, completion_tokens=1000, cost=0.0031)
    _chat(entorno.presupuesto(tope=0.01))
    assert _gastado(entorno.libro) == pytest.approx(0.0031)


def test_pide_a_openrouter_no_pasar_el_precio_maximo(entorno):
    _chat(entorno.presupuesto())
    assert entorno.enviados[0]["extra_body"] == {
        "provider": {"max_price": {"prompt": 2.0, "completion": 2.0}}}


def test_la_cache_se_consulta_antes_de_la_cota(entorno):
    _chat(entorno.presupuesto(tope=0.01), "igual")
    # Con el tope ya gastado, repetir lo pagado sale de la caché sin cortar ni llamar.
    assert _chat(entorno.presupuesto(tope=0.0001), "igual") == "r1"
    assert len(entorno.enviados) == 1


def test_el_sdk_no_reintenta_por_su_cuenta(monkeypatch, tmp_path):
    vistos = {}
    monkeypatch.setattr("nomos.llm.client.OpenAI", lambda **kw: vistos.update(kw))
    LLMClient(Settings(_env_file=None, llm_log_path=str(tmp_path / "l.jsonl"),
                       llm_cache_dir=str(tmp_path / "c")))
    assert vistos["max_retries"] == 0


def _juez_que_responde_otro_modelo(entorno, monkeypatch):
    # P1.22: el juez fijado con proveedor fijo; la respuesta trae otro modelo (ya se pagó).
    monkeypatch.setattr(entorno.client.settings, "model_judge", "caro")
    return lambda p: p.chat(role="judge", model="caro", messages=MENSAJES)


def test_modelo_no_coincide_anota_el_costo_real(entorno, monkeypatch):
    from nomos.llm.client import ModeloNoCoincide

    entorno.respuesta["usage"] = SimpleNamespace(prompt_tokens=10, completion_tokens=10, cost=0.0042)
    with pytest.raises(ModeloNoCoincide):
        _juez_que_responde_otro_modelo(entorno, monkeypatch)(entorno.presupuesto(tope=1))
    libro = json.loads(entorno.libro.read_text(encoding="utf-8"))
    assert libro["gastado_usd"] == pytest.approx(0.0042) and libro["sin_usage"] is False


def test_modelo_no_coincide_sin_costo_anota_la_cota_y_corta(entorno, monkeypatch):
    from nomos.llm.client import ModeloNoCoincide

    entorno.respuesta["usage"] = SimpleNamespace(prompt_tokens=10, completion_tokens=10)
    with pytest.raises(ModeloNoCoincide):
        _juez_que_responde_otro_modelo(entorno, monkeypatch)(entorno.presupuesto(tope=1))
    libro = json.loads(entorno.libro.read_text(encoding="utf-8"))
    assert libro["gastado_usd"] > 0 and libro["sin_usage"] is True
