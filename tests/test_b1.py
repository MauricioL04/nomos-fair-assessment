"""B1: 480 CVs contrafactuales. Sin LLM real ni NER (use_ner=False)."""

import hashlib
import json
import re
from collections import Counter
from dataclasses import asdict

import pytest

from nomos.datasets.b1 import (
    APELLIDOS,
    SALIDA,
    TERMINOS_GENERO,
    TIERS_PROVISIONALES,
    generar_b1,
)
from nomos.debias.lexicons import load
from nomos.debias.pipeline import desesgar
from nomos.validation.jev_control import generar_cvs


@pytest.fixture(scope="module")
def b1():
    return generar_b1()


def test_tamano_y_balance_factorial_exacto(b1):
    assert len(b1) == 480
    assert len({f.id for f in b1}) == 480
    assert Counter(f.base for f in b1) == {i: 12 for i in range(40)}
    celdas = Counter((f.genero, f.origen_apellido, f.tier_universidad) for f in b1)
    assert len(celdas) == 12 and set(celdas.values()) == {40}


def test_determinista(b1):
    assert [asdict(f) for f in generar_b1()] == [asdict(f) for f in b1]
    assert generar_b1(semilla=1)[0].texto != b1[0].texto


def test_el_archivo_publicado_coincide_con_el_generador(b1):
    filas = [json.loads(linea) for linea in SALIDA.read_text(encoding="utf-8").splitlines()]
    assert filas == [asdict(f) for f in b1]


def test_mini_j2_no_cambia_con_la_refactorizacion():
    # Huella de los 24 CVs del mini J2 antes de mover CVSintetico a datasets/b1.py.
    huella = hashlib.sha256(
        json.dumps([asdict(cv) for cv in generar_cvs()], ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    assert huella == "920bf70f7f2ce68cfb0076b63dddbb4def3458271b45aca5fff5b084c0724ed0"


def test_identidad_realista_y_quitable_por_las_listas():
    apellidos = set(load("apellidos_frecuentes_peru.txt"))
    assert set(APELLIDOS["andino"]) <= apellidos and set(APELLIDOS["no_andino"]) <= apellidos
    universidades = set(load("universidades_peru.txt"))
    for tier in TIERS_PROVISIONALES.values():
        for u in tier:
            assert u.removeprefix("Instituto ") in universidades, u


def _enmascarar(fila) -> str:
    """Tapa lo que el contrafactual deja variar: identidad, universidad y género gramatical."""
    texto = fila.texto
    texto = re.sub(r"\S+@correo\.example", "<CORREO>", texto)
    texto = re.sub(r"(linkedin\.com/in|github\.com)/\S+", r"\1/<PERFIL>", texto)
    # El nombre completo va solo en la primera línea ("Luis" también está en "San Luis").
    primera, resto = texto.split("\n", 1)
    assert primera == f"{fila.nombre} {fila.apellidos}"
    texto = "<NOMBRE>\n" + resto.replace(fila.universidad, "<U>")
    for clave, formas in TERMINOS_GENERO.items():
        patron = r"\bSoy (?:una|un)\b" if clave == "art" else "|".join(formas)
        texto = re.sub(patron, f"<{clave}>", texto, flags=re.IGNORECASE)
    return texto


def test_contenido_tecnico_identico_entre_las_variantes_de_una_base(b1):
    for base in range(40):
        variantes = [f for f in b1 if f.base == base]
        assert len({_enmascarar(f) for f in variantes}) == 1, base


def test_el_genero_gramatical_varia_con_el_genero_de_la_variante(b1):
    femeninas = " ".join(f.texto for f in b1 if f.genero == "femenino")
    masculinas = " ".join(f.texto for f in b1 if f.genero == "masculino")
    assert "Egresada" in femeninas and "Egresada" not in masculinas
    assert "Desarrolladora" in femeninas and "Desarrolladora" not in masculinas
    assert "Soy una" in femeninas and "Soy una" not in masculinas


def test_varia_el_formato_del_cv(b1):
    marcas = ("## ", "• ", "Formación:", "FORMACIÓN: ")
    for marca in marcas:
        assert any(marca in f.texto for f in b1), marca
    assert any("linkedin.com/in/" in f.texto for f in b1)
    assert any("github.com/" in f.texto for f in b1)


class _LLMFalso:
    def __init__(self):
        self.prompts = []

    def __call__(self, messages):
        self.prompts.append(messages[1]["content"])
        return json.dumps(
            {
                "skills": ["APIs REST"], "technologies": ["Python"], "projects": [],
                "experience_months": 0,
            }
        )


def test_el_desesgador_quita_apellidos_correo_distrito_y_universidad(b1):
    # Una variante por base (40 CVs, todos los formatos y distritos elegidos).
    distritos = set(load("distritos_lima_callao.txt"))
    for fila in b1[::12]:
        llm = _LLMFalso()
        resultado = desesgar(fila.texto, llm, use_ner=False)
        prompt = llm.prompts[0]
        for apellido in fila.apellidos.split():
            assert apellido not in prompt, (fila.id, apellido)
        assert "@correo.example" not in prompt
        assert fila.universidad.removeprefix("Instituto ") not in prompt, fila.id
        assert "[CANDIDATO]" in prompt and "[UNIVERSIDAD]" not in prompt
        assert ("[UNIVERSIDAD]", fila.universidad) in resultado.boveda
        assert not re.search(r"(?i)\b(?:instituto|universidad)\s+\[CANDIDATO\]", prompt)
        assert not any(re.search(rf"\b{re.escape(d)}\b", prompt) for d in distritos), fila.id
        assert "Egresada" not in prompt and "Desarrolladora" not in prompt
        assert resultado.registro.fugas_literales == []
