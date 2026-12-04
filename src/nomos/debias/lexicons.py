"""Listas peruanas para los reconocedores propios del paso 1 (detección local).

Complementan al NER genérico, que no conoce universidades ni distritos peruanos.
Las listas viven en data/lexicons/ para poder ampliarlas sin tocar código.
"""

from __future__ import annotations

import re
import unicodedata
from functools import cache
from pathlib import Path

LEXICON_DIR = Path(__file__).resolve().parents[3] / "data" / "lexicons"

PLACEHOLDERS = {
    "universidades_peru.txt": "[UNIVERSIDAD]",
    "distritos_lima_callao.txt": "[DISTRITO]",
    "apellidos_frecuentes_peru.txt": "[APELLIDO]",
}

# Distritos y apellidos coinciden con palabras comunes ("separado por comas", "flores",
# "torres"), así que solo se reemplazan escritos como nombre propio.
CASE_SENSITIVE = {"distritos_lima_callao.txt", "apellidos_frecuentes_peru.txt"}

# El lexicón incluye siglas/nombres cortos (Cibertec, SENATI, TECSUP). El tipo
# que los precede también identifica la institución y debe ir entero a la bóveda.
INSTITUTION_PREFIX = (
    r"\b(?:instituto|universidad|escuela|iestp|iest|ies|eestp|eest)"
    r"(?:[ \t]+(?:de|del|la|el|educaci[oó]n|superior|tecnol[oó]gic[oa]|"
    r"t[eé]cnic[oa]|privad[oa]|p[uú]blic[oa]|nacional))*[ \t]+"
)


@cache
def load(name: str) -> tuple[str, ...]:
    lines = (LEXICON_DIR / name).read_text(encoding="utf-8").splitlines()
    return tuple(line.strip() for line in lines if line.strip() and not line.startswith("#"))


def _strip_accents(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")


# Distritos que también son palabras comunes («Independencia de módulos»): solo cuentan tras «en»,
# «de», «distrito» o un separador, o seguidos de un separador o del fin de línea (la línea de
# contacto). F3-ANO-08; el NER sigue cubriendo el resto.
_DISTRITOS_COMUNES = {"Independencia", "Comas", "Bellavista", "La Victoria"}
_ANTES_LUGAR = r"(?:(?<=\b[Ee]n )|(?<=\b[Dd]e )|(?<=[Dd]istrito )|(?<=[,|:·–] )|(?<=[,|:·–]))"
# Seguido de coma solo si viene la ciudad («Independencia, Lima»): «Independencia, cohesión» no.
_DESPUES_LUGAR = r"(?=[ \t]*(?:[|·]|,\s*(?:Lima|Callao|Peru)\b|$))"
# Siglas que solo se tapan en el CV: «SET UP», «"status": "UP"» en el chat del ejercicio.
_SIGLAS_SOLO_CV = {"UP"}
# «UTP» también es el cable de red («cableado UTP Cat 6»).
_NO_ES_SIGLA = r"(?!(?i:\s*(?:cat\b|cable|categor)))"


def _patron(term: str, name: str) -> str:
    """Regex de un término de la lista (ya sin tildes), con sus banderas en línea.

    Universidades (F3-ANO-03): las siglas solo en mayúsculas o como nombre propio («Senati»),
    también con puntos («P.U.C.P.»); los nombres admiten guion por espacio («Toulouse-Lorrain»)
    y «Univ.» o «U.» por «Universidad». Distritos y apellidos: tal cual, sensibles a mayúsculas.
    """
    if name != "universidades_peru.txt":
        bandera = "" if name in CASE_SENSITIVE else "(?i)"
        t = re.escape(term)
        if term in _DISTRITOS_COMUNES:
            return rf"(?m){bandera}(?:{_ANTES_LUGAR}\b{t}\b|\b{t}\b{_DESPUES_LUGAR})"
        return rf"{bandera}\b{t}\b"
    prefijo = rf"(?i:{INSTITUTION_PREFIX})?"
    if term.isalpha() and term.isupper():
        formas = [r"\.\s?".join(term) + r"\.?", term] + ([term.capitalize()] if len(term) >= 3 else [])
        return rf"{prefijo}(?<![\w.])(?:{'|'.join(formas)})(?!\w){_NO_ES_SIGLA}"
    resto = term.removeprefix("Universidad ")
    universidad = r"(?:Universidad|Univ\.|U\.?)\s+" if resto != term else ""
    nombre = r"[\s-]+".join(re.escape(p) for p in resto.split())
    return rf"(?i:{prefijo}\b{universidad}{nombre}\b)"


def replace_lexicon_terms(text: str, name: str, *, es_cv: bool = False) -> tuple[str, list[str]]:
    """Reemplaza por su etiqueta cada término de la lista (sin distinguir tildes ni mayúsculas).
    Sin `es_cv`, las siglas de `_SIGLAS_SOLO_CV` no se tapan.

    Devuelve el texto limpio y los términos encontrados, para el registro auditable.
    """
    placeholder = PLACEHOLDERS[name]
    found: list[str] = []
    # En NFC cada letra con tilde es un solo carácter, así que el texto sin tildes
    # tiene la misma longitud y sus índices sirven sobre el original.
    text = unicodedata.normalize("NFC", text)
    # Las entradas largas primero, para que "Universidad Nacional de Ingeniería" gane a "UNI".
    for term in sorted(load(name), key=len, reverse=True):
        if term in _SIGLAS_SOLO_CV and not es_cv:
            continue
        pattern = re.compile(_patron(_strip_accents(term), name))
        matches = list(pattern.finditer(_strip_accents(text)))
        # De derecha a izquierda, para que cada reemplazo no desplace los índices pendientes.
        for m in reversed(matches):
            found.append(text[m.start() : m.end()])
            text = text[: m.start()] + placeholder + text[m.end() :]
    return text, found
