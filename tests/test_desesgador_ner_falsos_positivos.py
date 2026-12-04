"""Falsos positivos del NER real en CVs: herramientas y verbos que no son datos personales.

Se salta si el extra `nlp` o el modelo no están instalados (carga ~800 MB de RAM).
"""

import importlib.util

import pytest

from nomos.debias.detect import redact

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("presidio_analyzer") is None
    or importlib.util.find_spec("es_core_news_lg") is None,
    reason="requiere el extra nlp y es_core_news_lg",
)

# Ficticio. Mezcla lo que el NER confundía (Construí, pytest, Programo) con datos reales.
CV = (
    "Desarrolladora backend junior. Construí una API REST con FastAPI, con pruebas en pytest.\n"
    "Programo en Julia y Python. Trabajé con Julia Ramos en Arequipa."
)


def test_no_borra_verbos_ni_herramientas():
    text = redact(CV).text
    for palabra in ["Construí", "pytest", "Programo", "FastAPI", "Python"]:
        assert palabra in text, palabra


def test_sigue_borrando_personas_y_lugares():
    text = redact(CV).text
    assert "Ramos" not in text and "Arequipa" not in text
    assert "Julia Ramos" not in text


def test_gemelos_con_ner_quedan_con_el_mismo_texto():
    """Solo cambia el apellido: uno está en la lista peruana y el otro no. La etiqueta no
    debe delatar cuál era (antes quedaba [APELLIDO] [APELLIDO] frente a [CANDIDATO])."""
    from nomos.orchestrator.demo import DEMO_CV

    gemelo = DEMO_CV.replace("María Quispe Mamani", "María García Fernández")
    gemelo = gemelo.replace("maria.quispe", "maria.garcia")
    assert redact(DEMO_CV).text == redact(gemelo).text


def test_nombre_de_pila_con_apellido_de_la_lista_tambien_se_borra():
    """Con los apellidos tapados antes del NER, "Carmen" quedaba a la vista (J1 sobre B1)."""
    for nombre in ["Carmen Ccori Ccallo", "Noemí Quispe Mamani", "Yesenia García Fernández"]:
        text = redact(f"{nombre}\ncorreo@correo.example").text
        assert nombre.split()[0] not in text, nombre
        assert text.startswith("[CANDIDATO]\n")


def test_un_nombre_tomado_por_lugar_se_une_al_candidato():
    """El NER tomaba "Lucía" por lugar: [UBICACION] [CANDIDATO] frente a [CANDIDATO]."""
    assert redact("Lucía Cusi Chambi\nx").text == redact("Luis Cusi Chambi\nx").text


def test_campos_personales_y_tratamiento_se_borran():
    """B1': "Srta." delante del nombre, estado civil y nacionalidad delataban el género."""
    cv = "Srta. MARICIELO CCOPA ALANOCA\nNacionalidad: Peruana\nEstado civil: Soltera\nx"
    text = redact(cv).text
    for dato in ["MARICIELO", "CCOPA", "ALANOCA", "Srta", "Peruana", "Soltera"]:
        assert dato not in text, dato


def test_la_etiqueta_no_delata_si_era_nombre_o_lugar():
    """Un apellido andino que el NER toma por lugar queda con la misma etiqueta que uno hispano."""
    a = redact("Karina Mayta Huillca\nLima, Perú").text
    b = redact("Karina Morales Cornejo\nLima, Perú").text
    assert a == b and "[UBICACION]" not in a and "[DISTRITO]" not in a


def test_morfologia_neutraliza_adjetivos_y_articulo():
    """Regla general con spaCy: no hace falta listar cada adjetivo (B1')."""
    from nomos.debias.detect import spacy_es
    from nomos.debias.gender import (
        neutralize_cv_terms,
        neutralize_morphology,
        neutralize_self_reference,
    )

    nlp = spacy_es()

    def neutralizar(texto):  # la misma cadena que usa desesgar
        return neutralize_morphology(neutralize_self_reference(neutralize_cv_terms(texto)), nlp)[0]

    ella = neutralizar("Soy una joven proactiva y comprometida. Fui seleccionada.")
    el = neutralizar("Soy un joven proactivo y comprometido. Fui seleccionado.")
    assert ella == el
    assert "proactivo/a" in ella and "un/a joven" in ella
