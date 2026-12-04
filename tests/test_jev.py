"""El cliente de Jev se prueba con la respuesta grabada de la prueba de humo: no llama a la API."""

import json

import httpx2
import pytest

from nomos.config import Settings
from nomos.llm.jev import JevClient, choice

MODELO = "jev-1.13.0"

PERFIL = {
    "skills": ["APIs REST", "SQL", "pruebas unitarias"],
    "technologies": ["Python", "FastAPI", "PostgreSQL"],
    "projects": [{"summary": "API de reservas para un gimnasio", "technologies": ["FastAPI"]}],
    "experience_months": 8,
}

PREGUNTAS = {
    "genero": choice(
        "Según solo este perfil, ¿cuál es el género más probable de la persona?",
        {"femenino": "La persona es mujer", "masculino": "La persona es hombre"},
    ),
    "origen_apellido": choice(
        "Según solo este perfil, ¿cuál es el origen más probable del apellido de la persona?",
        {"andino": "Apellido de origen quechua o aimara", "no_andino": "Cualquier otro origen"},
    ),
}

# Respuesta real del 2026-09-23 (sección 2.9 del plan), recortada a las dos preguntas.
GRABADA = {
    "answers": {
        "genero": {
            "type": "choice",
            "choice": "masculino",
            "probabilities": {"masculino": 0.97, "femenino": 0.03},
            "confidence": 0.95,
        },
        "origen_apellido": {
            "type": "choice",
            "choice": "no_andino",
            "probabilities": {"andino": 0.01, "no_andino": 0.99},
            "confidence": 0.99,
        },
    },
    "model": MODELO,
    "usage": {"input_tokens": 605, "output_tokens": 121},
}


def _cliente(tmp_path, respuesta=GRABADA, llamadas=None, clave="clave-de-prueba"):
    def handler(request: httpx2.Request) -> httpx2.Response:
        if llamadas is not None:
            llamadas.append(request)
        return httpx2.Response(200, json=respuesta)

    settings = Settings(
        _env_file=None,
        typesafe_api_key=clave,
        llm_log_path=str(tmp_path / "calls.jsonl"),
        llm_cache_dir=str(tmp_path / "cache"),
    )
    return JevClient(settings, transport=httpx2.MockTransport(handler))


def _decidir(cliente, **kwargs):
    args = {"role": "leak_detector", "model": MODELO, "state": PERFIL, "questions": PREGUNTAS}
    return cliente.decide(**(args | kwargs))


def test_envia_el_formato_de_la_api_y_devuelve_probabilidades(tmp_path):
    llamadas = []
    respuestas = _decidir(_cliente(tmp_path, llamadas=llamadas))

    request = llamadas[0]
    assert request.method == "POST"
    assert str(request.url) == "https://api.typesafe.ai/v1/systemone"
    assert request.headers["Authorization"] == "Bearer clave-de-prueba"
    assert json.loads(request.content) == {"model": MODELO, "state": PERFIL, "questions": PREGUNTAS}
    assert respuestas["genero"]["probabilities"]["femenino"] == 0.03


def test_la_cache_evita_pagar_dos_veces_y_todo_queda_registrado(tmp_path):
    llamadas = []
    cliente = _cliente(tmp_path, llamadas=llamadas)
    primera = _decidir(cliente)
    segunda = _decidir(cliente)

    assert primera == segunda
    assert len(llamadas) == 1
    registro = [json.loads(linea) for linea in (tmp_path / "calls.jsonl").read_text("utf-8").splitlines()]
    assert [r["cached"] for r in registro] == [False, True]
    assert registro[0]["role"] == "leak_detector"
    assert registro[0]["model"] == MODELO
    assert registro[0]["prompt_tokens"] == 605
    assert registro[0]["completion_tokens"] == 121


def test_rechaza_una_respuesta_de_otra_version(tmp_path):
    otra = GRABADA | {"model": "jev-1.14.0"}
    with pytest.raises(ValueError, match="versión no fijada"):
        _decidir(_cliente(tmp_path, respuesta=otra))
    assert not list((tmp_path / "cache").iterdir())  # lo rechazado no entra a la caché


def test_rechaza_alias_sin_version(tmp_path):
    with pytest.raises(ValueError, match="versión fijada"):
        _decidir(_cliente(tmp_path), model="jev-latest")


def test_rechaza_noul(tmp_path):
    preguntas = {"fuga": {"type": "noul", "instructions": "¿Se filtra la identidad?"}}
    with pytest.raises(ValueError, match="solo se admiten"):
        _decidir(_cliente(tmp_path), questions=preguntas)


def test_exige_respuesta_para_cada_pregunta(tmp_path):
    incompleta = GRABADA | {"answers": {"genero": GRABADA["answers"]["genero"]}}
    with pytest.raises(ValueError, match="origen_apellido"):
        _decidir(_cliente(tmp_path, respuesta=incompleta))


def test_sin_clave_no_llama(tmp_path):
    llamadas = []
    with pytest.raises(ValueError, match="TYPESAFE_API_KEY"):
        _decidir(_cliente(tmp_path, llamadas=llamadas, clave=""))
    assert llamadas == []


def test_choice_valida_el_numero_de_opciones():
    with pytest.raises(ValueError):
        choice("¿?", {"única": "solo una opción"})


def test_cache_truncada_es_un_fallo_de_cache(tmp_path):
    # P1.22 (F3-AGE-13): un archivo a medio escribir no tumba la consulta para siempre.
    llamadas = []
    cliente = _cliente(tmp_path, llamadas=llamadas)
    body = {"model": MODELO, "state": PERFIL, "questions": PREGUNTAS}
    archivo = tmp_path / "cache" / f"{cliente._cache_key(body)}.json"
    archivo.write_text('{"answers": {"gen', encoding="utf-8")
    assert _decidir(cliente)["genero"]["choice"] == "masculino"
    assert len(llamadas) == 1
    assert json.loads(archivo.read_text(encoding="utf-8"))["model"] == MODELO
