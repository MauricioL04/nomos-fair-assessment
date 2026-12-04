"""Política de sensibilidad: un rol con datos personales no sale hacia un modelo no permitido.

Sin llamadas reales: el cliente OpenAI y la API de Jev se reemplazan por falsos.
"""

import warnings
from types import SimpleNamespace

import httpx2
import pytest
from fastapi.testclient import TestClient

from nomos.api.main import app
from nomos.api.sessions import InMemoryStore, get_runtime, get_store
from nomos.config import Settings
from nomos.llm.client import LLMClient
from nomos.llm.jev import JevClient, choice
from nomos.llm.policy import (
    AdvertenciaSensibilidad,
    ModeloNoPermitido,
    nivel_de,
    verificar,
    verificar_modelos,
)
from nomos.orchestrator.demo import DEMO_CV, FakeLLM

MENSAJES = [{"role": "user", "content": "hola"}]


def _settings(tmp_path, **kw) -> Settings:
    return Settings(
        _env_file=None,
        llm_api_key="clave-falsa",
        typesafe_api_key="clave-falsa",
        llm_log_path=str(tmp_path / "llm_calls.jsonl"),
        llm_cache_dir=str(tmp_path / "cache"),
        **kw,
    )


class _OpenAIFalso:
    """Imita `client.chat.completions.create` y cuenta las llamadas."""

    def __init__(self):
        self.llamadas = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.llamadas.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))],
            usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1),
        )


def _cliente(settings):
    cliente = LLMClient(settings)
    cliente._client = _OpenAIFalso()
    return cliente


def test_niveles_del_inventario():
    assert nivel_de("anonymizer") == "pii"
    assert nivel_de("baseline_screener") == "sintetico"
    assert nivel_de("leak_detector_control") == "sintetico"
    for rol in ("assistant", "judge", "interviewer", "leak_detector", "one_shot_validation"):
        assert nivel_de(rol) == "anonimo"
    assert nivel_de("rol_nuevo_sin_clasificar") == "pii"  # falla cerrado


def test_bloquea_rol_pii_con_modelo_no_permitido(tmp_path):
    settings = _settings(tmp_path, llm_politica_modo="bloquear", llm_permitidos_pii="local/")
    cliente = _cliente(settings)
    with pytest.raises(ModeloNoPermitido, match="anonymizer"):
        cliente.chat(role="anonymizer", model="proveedor/modelo-x", messages=MENSAJES)
    assert cliente._client.llamadas == []  # nada salió
    assert not (tmp_path / "llm_calls.jsonl").exists()


def test_bloquea_aunque_la_respuesta_este_en_cache(tmp_path):
    abierto = _cliente(_settings(tmp_path, llm_politica_modo="desactivada"))
    abierto.chat(role="anonymizer", model="proveedor/modelo-x", messages=MENSAJES)
    cerrado = _cliente(_settings(tmp_path, llm_politica_modo="bloquear"))
    with pytest.raises(ModeloNoPermitido):
        cerrado.chat(role="anonymizer", model="proveedor/modelo-x", messages=MENSAJES)


def test_deja_pasar_pii_con_prefijo_permitido(tmp_path):
    settings = _settings(tmp_path, llm_politica_modo="bloquear", llm_permitidos_pii="local/, otro/")
    cliente = _cliente(settings)
    assert cliente.chat(role="anonymizer", model="local/modelo-1", messages=MENSAJES) == "ok"
    assert len(cliente._client.llamadas) == 1


def test_roles_anonimos_y_sinteticos_pasan_con_la_configuracion_por_defecto(tmp_path):
    settings = _settings(tmp_path, llm_politica_modo="bloquear")
    cliente = _cliente(settings)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for rol in ("assistant", "judge", "baseline_screener", "one_shot_validation"):
            assert cliente.chat(role=rol, model="cualquiera/modelo", messages=MENSAJES) == "ok"


def test_modo_advertir_avisa_y_no_corta_el_flujo(tmp_path):
    cliente = _cliente(_settings(tmp_path, llm_politica_modo="advertir"))
    with pytest.warns(AdvertenciaSensibilidad, match="anonymizer"):
        assert cliente.chat(role="anonymizer", model="proveedor/modelo-x", messages=MENSAJES) == "ok"
    assert len(cliente._client.llamadas) == 1


def test_modelo_vacio_lo_sigue_rechazando_el_cliente(tmp_path):
    cliente = _cliente(_settings(tmp_path, llm_politica_modo="bloquear"))
    with pytest.raises(ValueError, match="No hay modelo configurado"):
        cliente.chat(role="anonymizer", model="", messages=MENSAJES)


def test_jev_aplica_la_misma_politica(tmp_path):
    def handler(request):  # si la política falla, nunca se llega aquí
        raise AssertionError("no debía llamar a la API")

    settings = _settings(tmp_path, llm_politica_modo="bloquear")
    jev = JevClient(settings, transport=httpx2.MockTransport(handler))
    pregunta = {"g": choice("¿?", {"a": "A", "b": "B"})}
    with pytest.raises(ModeloNoPermitido, match="rol_sin_clasificar"):
        jev.decide(role="rol_sin_clasificar", model="jev-1.13.0", state="x", questions=pregunta)


def test_verificar_modelos_de_un_runtime(tmp_path):
    settings = _settings(tmp_path, llm_politica_modo="advertir")
    modelos = {"anonymizer": "proveedor/x", "assistant": "proveedor/x", "judge": ""}
    with pytest.warns(AdvertenciaSensibilidad):
        problemas = verificar_modelos(modelos, settings)
    assert len(problemas) == 1 and "anonymizer" in problemas[0]
    assert verificar("anonymizer", "proveedor/x", _settings(tmp_path, llm_politica_modo="desactivada")) is None


@pytest.fixture
def entorno_env(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # sin .env y con runs/ en el temporal
    monkeypatch.setenv("LLM_API_KEY", "clave-falsa")
    monkeypatch.setenv("LLM_POLITICA_MODO", "bloquear")
    monkeypatch.setenv("MODEL_ANONYMIZER", "proveedor/modelo-x")
    monkeypatch.setenv("MODEL_ASSISTANT", "proveedor/modelo-x")
    monkeypatch.setenv("MODEL_JUDGE", "proveedor/modelo-x")
    get_runtime.cache_clear()
    yield monkeypatch
    get_runtime.cache_clear()
    app.dependency_overrides.clear()


def test_runtime_real_falla_al_arrancar_si_pii_no_esta_permitido(entorno_env):
    from fastapi import HTTPException

    with pytest.raises(HTTPException, match="anonymizer") as error:
        get_runtime()
    assert error.value.status_code == 503
    assert isinstance(error.value.__cause__, ModeloNoPermitido)
    assert "LLM_PERMITIDOS_PII" in error.value.detail


def test_demo_con_llm_falso_sigue_funcionando(entorno_env):
    entorno_env.setenv("NOMOS_DEMO", "1")
    runtime = get_runtime()  # no verifica: el LLM falso no manda datos a ningún lado
    assert isinstance(runtime.llm, FakeLLM)
    app.dependency_overrides[get_runtime] = lambda: runtime
    app.dependency_overrides[get_store] = InMemoryStore
    r = TestClient(app).post("/sesiones", json={"consentimiento": True, "cv": DEMO_CV, "demografia": {}})
    assert r.status_code == 201
