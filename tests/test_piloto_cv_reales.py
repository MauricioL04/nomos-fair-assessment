"""Piloto con CV reales (`experiments/piloto_cv_reales.py`) sobre CV SINTÉTICOS: nombres, correos y
teléfonos inventados aquí. Se salta sin el extra `nlp` y es_core_news_lg (carga ~800 MB)."""

import importlib.util
import json

import docx
import pytest
from cv_sinteticos import pdf

from experiments import piloto_cv_reales as piloto
from nomos.debias.rewrite import PerfilNeutro

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("presidio_analyzer") is None
    or importlib.util.find_spec("es_core_news_lg") is None,
    reason="requiere el extra nlp y es_core_news_lg",
)

# Inventados: no corresponden a nadie.
CV_TEXTO = """Zoraida Quintanilla Berrospi
zoraida.quintanilla.falso@ejemplo.test | +51 987 654 321 | linkedin.com/in/zquintanilla-falso
DNI 40404040

EXPERIENCIA
Desarrolladora backend en una empresa de logística (2023 - 2025). APIs REST con Python y FastAPI.

HABILIDADES
Python, SQL, Docker, FastAPI

EDUCACIÓN
Universidad Nacional de Ingeniería
"""

CV_DOCX = [
    "Wilfredo Anchante Llacsahuanga",
    "wanchante.falso@ejemplo.test · 912 345 678",
    "EXPERIENCIA",
    "Programador en una startup (2022 - 2024): servicios en Java y Spring Boot.",
    "HABILIDADES",
    "Java, Spring Boot, PostgreSQL",
]

CV_PDF = [(72, 780, "Eustaquia Pomahuacre Ninahuanca"), (72, 760, "eustaquia.falso@ejemplo.test"),
          (72, 730, "HABILIDADES"), (72, 715, "JavaScript, React, Node.js")]

SECRETOS = ["Zoraida", "Quintanilla", "Berrospi", "zoraida.quintanilla.falso", "987 654 321",
            "40404040", "Wilfredo", "Anchante", "Llacsahuanga", "wanchante", "Eustaquia",
            "Pomahuacre", "Ninahuanca", "ejemplo.test", "Intruso", "Nacional de Ingenier"]


@pytest.fixture
def carpeta(tmp_path):
    (tmp_path / "cv_001.txt").write_text(CV_TEXTO, encoding="utf-8")
    documento = docx.Document()
    for linea in CV_DOCX:
        documento.add_paragraph(linea)
    documento.save(tmp_path / "cv_002.docx")
    (tmp_path / "cv_003.pdf").write_bytes(pdf(CV_PDF))
    (tmp_path / "cv_005.pdf").write_bytes(pdf([], foto=True))  # escaneado: sin texto
    (tmp_path / "cv_004.txt").write_text("Intruso Sinpermiso Nadie\nHABILIDADES\nGo\n", encoding="utf-8")
    (tmp_path / "autorizados.txt").write_text(
        "cv_001.txt\ncv_002.docx\ncv_003.pdf\ncv_005.pdf\nno_existe.pdf\n", encoding="utf-8")
    return tmp_path


@pytest.fixture
def sin_llm(monkeypatch):
    """Cualquier llamada a un LLM o a Jev hace fallar la prueba, aunque el script la capture."""
    llamadas = []

    def prohibido(*_a, **_k):
        llamadas.append(1)
        raise AssertionError("se llamó a un LLM")

    monkeypatch.setattr("nomos.llm.client.LLMClient.chat", prohibido)
    monkeypatch.setattr("nomos.llm.jev.JevClient.decide", prohibido)
    monkeypatch.setattr("nomos.debias.rewrite.llm_desde_cliente", prohibido)
    monkeypatch.setattr("nomos.agents.anonymizer.llm_desde_cliente", prohibido)
    yield
    assert not llamadas, "se llamó a un LLM"


def test_sin_autorizados_no_procesa_nada(tmp_path, sin_llm):
    (tmp_path / "cv_001.txt").write_text(CV_TEXTO, encoding="utf-8")
    assert piloto.cargar_autorizados(tmp_path) is None
    assert piloto.procesar(tmp_path) is None


def test_detecta_fugas_plantadas(sin_llm):
    perfil = PerfilNeutro(skills=["APIs REST", "Zoraida", "zoraida.quintanilla.falso@ejemplo.test",
                                  "+51 987 654 321", "linkedin.com/in/zquintanilla-falso", "40404040",
                                  "Av. Los Pinos 123", "Universidad Nacional de Ingeniería",
                                  "egresada"],
                          experience_months=24)
    fugas = piloto.medir_fugas(CV_TEXTO, perfil, boveda=[], nlp=piloto.nlp_es())
    for tipo in ["correo", "telefono", "url_perfil", "dni", "direccion", "nombre_persona",
                 "universidad", "genero_marcado"]:
        assert fugas[tipo] >= 1, tipo
    limpio = PerfilNeutro(skills=["APIs REST", "Python"], technologies=["FastAPI"], experience_months=24)
    assert not any(piloto.medir_fugas(CV_TEXTO, limpio, boveda=[], nlp=piloto.nlp_es()).values())


def test_procesa_solo_autorizados_y_guarda_solo_agregados(carpeta, tmp_path_factory, sin_llm):
    salida = tmp_path_factory.mktemp("res") / "piloto.json"
    agregados = piloto.procesar(carpeta, salida=salida)
    assert agregados["n_autorizados"] == 5
    assert agregados["ingeridos_por_formato"] == {"docx": 1, "pdf": 1, "texto": 1}
    assert agregados["fallos"] == {"no_encontrado": 1, "sin_texto_pdf": 1}
    assert agregados["detectado_en_originales"]["cv_con_nombre"] >= 1
    assert agregados["modo"]["llm"] is False and agregados["modo"]["a1_local"] is True
    crudo = salida.read_bytes()
    assert b"\r\n" not in crudo
    texto = crudo.decode("utf-8")
    assert json.loads(texto) == agregados
    for secreto in [*SECRETOS, "cv_00", "no_existe"]:
        assert secreto.lower() not in texto.lower(), secreto
