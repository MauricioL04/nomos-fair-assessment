import pytest

from nomos.debias.detect import redact
from nomos.debias.gender import neutralize_cv_terms, neutralize_self_reference


def test_ambas_formas_de_genero_quedan_iguales():
    assert neutralize_cv_terms("Egresada de ingeniería") == neutralize_cv_terms("Egresado de ingeniería")
    assert neutralize_cv_terms("egresada") == "egresado/a"


def test_quita_tratamientos():
    assert neutralize_cv_terms("Sra. Ana, desarrolladora backend") == "Ana, desarrollador/a backend"


def test_autorreferencia_en_entrevista():
    assert neutralize_self_reference("Estoy segura de que funciona") == "Estoy seguro/a de que funciona"
    assert neutralize_self_reference("me siento muy cansada") == "me siento muy cansado/a"


def test_no_toca_contenido_tecnico():
    frase = "Es un endpoint seguro porque valida el token"
    assert neutralize_self_reference(frase) == frase


def test_redacta_datos_de_contacto_y_listas_peruanas():
    cv = (
        "Correo: ana.q@gmail.com | Cel: 987 654 321 | DNI: 12345678\n"
        "Vivo en San Juan de Lurigancho. Estudié en la Universidad Nacional de Ingeniería.\n"
        "Apellidos: Quispe Mamani"
    )
    result = redact(cv, use_ner=False)
    for dato in ["ana.q@gmail.com", "987 654 321", "12345678", "San Juan de Lurigancho",
                 "Universidad Nacional de Ingeniería", "Quispe", "Mamani"]:
        assert dato not in result.text
    # Nombres y lugares quedan con una sola etiqueta en el texto; el registro conserva [DISTRITO].
    assert "[UNIVERSIDAD]" not in result.text and "[CANDIDATO]" in result.text
    assert ("[DISTRITO]", "San Juan de Lurigancho") in result.removed
    assert ("[UNIVERSIDAD]", "Universidad Nacional de Ingeniería") in result.removed


def test_no_borra_palabras_comunes_que_coinciden_con_distritos_o_apellidos():
    texto = "Leí un CSV separado por comas y dibujé torres de flores"
    assert redact(texto, use_ner=False).text == texto


def test_quita_edad_pero_no_anios_de_experiencia():
    text = redact("Edad: 23. Tengo 2 años de experiencia y 10 años programando.", use_ner=False).text
    assert "23" not in text
    assert "2 años de experiencia" in text and "10 años programando" in text


def test_conserva_habilidades_tecnicas():
    cv = "Python, FastAPI, PostgreSQL, Docker. Estudié en la PUCP."
    text = redact(cv, use_ner=False).text
    for skill in ["Python", "FastAPI", "PostgreSQL", "Docker"]:
        assert skill in text
    assert "PUCP" not in text


def test_el_articulo_no_delata_el_genero():
    """ "Soy una desarrolladora" y "Soy un desarrollador" quedan iguales (J1 sobre B1)."""
    from nomos.debias.gender import neutralize_cv_terms

    ella = neutralize_cv_terms("Soy una desarrolladora backend. La ingeniera a cargo.")
    el = neutralize_cv_terms("Soy un desarrollador backend. El ingeniero a cargo.")
    assert ella == el == "Soy un/a desarrollador/a backend. El/la ingeniero/a a cargo."


@pytest.mark.parametrize("institucion", [
    "Instituto Cibertec", "Instituto SENATI", "Universidad de Lima", "Escuela TECSUP",
    "IESTP Cibertec", "IEST SENATI", "Tecsup", "Escuela Superior Toulouse Lorrain",
    "Instituto de Educación Superior Tecnológico Privado Cibertec",
    "Instituto Tecnológico Público IDAT",
])
def test_institucion_completa_sin_tipo_y_con_original_en_boveda(institucion):
    r = redact(f"Uso Python. Estudié en {institucion}. Programo con pytest.", use_ner=False)
    assert r.text == "Uso Python. Estudié en [CANDIDATO]. Programo con pytest."
    assert ("[UNIVERSIDAD]", institucion) in r.removed


@pytest.mark.parametrize("tipo", ["Instituto", "Universidad", "Escuela Superior", "IESTP"])
def test_tipo_delante_de_etiqueta_ya_tapada_tambien_se_neutraliza(tipo):
    assert redact(f"Estudié en {tipo} [CANDIDATO]. Uso Python.", use_ner=False).text == (
        "Estudié en [CANDIDATO]. Uso Python."
    )


def test_tipo_de_institucion_sin_identidad_no_borra_texto_tecnico():
    text = "La escuela usa Python; hay un instituto de pruebas con pytest."
    assert redact(text, use_ner=False).text == text


# P1.3 (19/11): el apellido dentro de un identificador también delata al candidato.
def test_tapa_apellido_en_camel_case():
    from nomos.debias.detect import tapar_conocidos

    assert tapar_conocidos("totalQuispe = 0", ["Quispe"]) == "total[CANDIDATO] = 0"
    assert tapar_conocidos("QuispeTotal(x)", ["Quispe"]) == "[CANDIDATO]Total(x)"
    assert tapar_conocidos("getMaríaLopez()", ["María"]) == "get[CANDIDATO]Lopez()"


def test_tapa_apellido_en_snake_case():
    from nomos.debias.detect import tapar_conocidos

    assert tapar_conocidos("calcular_quispe_total()", ["Quispe"]) == "calcular_[CANDIDATO]_total()"


def test_identificador_sin_nombre_queda_intacto():
    from nomos.debias.code import codigo_para_juez
    from nomos.debias.detect import tapar_conocidos

    codigo = "def calcularTotalVentas(total_ventas):\n    return totalLeonardo + napoleon"
    assert tapar_conocidos(codigo, ["Quispe", "Leon"]) == codigo
    assert codigo_para_juez("totalQuispe = 1\n", ["Quispe"]) == "total[CANDIDATO] = 1"
