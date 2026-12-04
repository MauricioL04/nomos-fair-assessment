"""Paso 3 del Desesgador: neutralización del género gramatical en español.

Ambas formas (masculina y femenina) se llevan a la misma forma neutra. Si solo se
cambiara la femenina, la masculina seguiría delatando el género.
"""

from __future__ import annotations

import re
from collections.abc import Callable

# Términos de CV con marca de género → forma neutra.
_CV_TERMS: dict[tuple[str, str], str] = {
    ("egresado", "egresada"): "egresado/a",
    ("titulado", "titulada"): "titulado/a",
    # «Graduada» a inicio de línea spaCy la toma como PROPN y el NER la borra como nombre (F3-ANO-04).
    ("graduado", "graduada"): "graduado/a",
    ("colegiado", "colegiada"): "colegiado/a",
    ("licenciado", "licenciada"): "licenciado/a",
    ("becado", "becada"): "becado/a",
    ("ingeniero", "ingeniera"): "ingeniero/a",
    ("desarrollador", "desarrolladora"): "desarrollador/a",
    ("programador", "programadora"): "programador/a",
    ("coordinador", "coordinadora"): "coordinador/a",
    ("investigador", "investigadora"): "investigador/a",
    ("delegado", "delegada"): "delegado/a",
    ("voluntario", "voluntaria"): "voluntario/a",
    ("jefe", "jefa"): "jefe/a",
    ("fundador", "fundadora"): "fundador/a",
    ("encargado", "encargada"): "encargado/a",
    ("alumno", "alumna"): "alumno/a",
    # Roles y distinciones frecuentes en CVs (sustantivos: la morfología de spaCy no los cubre).
    ("bachiller", "bachillera"): "bachiller",
    ("ganador", "ganadora"): "ganador/a",
    ("campeón", "campeona"): "campeón/a",
    ("subcampeón", "subcampeona"): "subcampeón/a",
    ("becario", "becaria"): "becario/a",
    ("técnico", "técnica"): "técnico/a",
    ("colaborador", "colaboradora"): "colaborador/a",
    ("trabajador", "trabajadora"): "trabajador/a",
    ("asesor", "asesora"): "asesor/a",
    ("diseñador", "diseñadora"): "diseñador/a",
    ("administrador", "administradora"): "administrador/a",
    ("supervisor", "supervisora"): "supervisor/a",
    ("consultor", "consultora"): "consultor/a",
    ("instructor", "instructora"): "instructor/a",
    ("tutor", "tutora"): "tutor/a",
    ("organizador", "organizadora"): "organizador/a",
    ("expositor", "expositora"): "expositor/a",
    ("secretario", "secretaria"): "secretario/a",
    ("tesorero", "tesorera"): "tesorero/a",
    ("presidente", "presidenta"): "presidente/a",
    ("doctorando", "doctoranda"): "doctorando/a",
    # Gemelos de B1″ (P1.21): a inicio de línea spaCy toma «Embajadora», «Mentora», «Enfocada» por
    # nombre propio y la morfología no los ve; el texto limpio difería en 150 de 240 pares.
    ("embajador", "embajadora"): "embajador/a",
    ("mentor", "mentora"): "mentor/a",
    ("cofundador", "cofundadora"): "cofundador/a",
    ("director", "directora"): "director/a",
    ("subdirector", "subdirectora"): "subdirector/a",
    ("autor", "autora"): "autor/a",
    ("coautor", "coautora"): "coautor/a",
    ("creador", "creadora"): "creador/a",
    ("capacitador", "capacitadora"): "capacitador/a",
    ("facilitador", "facilitadora"): "facilitador/a",
    ("evaluador", "evaluadora"): "evaluador/a",
    ("enfocado", "enfocada"): "enfocado/a",
    ("apasionado", "apasionada"): "apasionado/a",
    ("interesado", "interesada"): "interesado/a",
    ("comprometido", "comprometida"): "comprometido/a",
    ("orientado", "orientada"): "orientado/a",
    ("especializado", "especializada"): "especializado/a",
    # No «certificado» ni «diplomado»: también son sustantivos («Diplomado en Ciencia de Datos»).
    ("seleccionado", "seleccionada"): "seleccionado/a",
    ("motivado", "motivada"): "motivado/a",
    # Estado civil y nacionalidad sueltos (el campo "Estado civil: …" se borra entero en el paso 1).
    ("soltero", "soltera"): "soltero/a",
    ("casado", "casada"): "casado/a",
    ("peruano", "peruana"): "peruano/a",
    ("venezolano", "venezolana"): "venezolano/a",
    ("colombiano", "colombiana"): "colombiano/a",
    ("boliviano", "boliviana"): "boliviano/a",
    ("ecuatoriano", "ecuatoriana"): "ecuatoriano/a",
    ("chileno", "chilena"): "chileno/a",
    ("argentino", "argentina"): "argentino/a",
}

# Parentesco (F3-ANO-14): «Hija de agricultores», «Madre de dos niños». Solo en el CV: en el chat
# del ejercicio son texto técnico («proceso hijo», «tabla madre»).
_PARENTESCO: dict[tuple[str, str], str] = {
    ("hijo", "hija"): "hijo/a",
    ("esposo", "esposa"): "esposo/a",
    ("novio", "novia"): "novio/a",
    ("padre", "madre"): "madre/padre",
}

# Adjetivos autorreferidos frecuentes en la entrevista ("estoy segura").
_SELF_ADJECTIVES: dict[tuple[str, str], str] = {
    ("seguro", "segura"): "seguro/a",
    ("convencido", "convencida"): "convencido/a",
    ("nervioso", "nerviosa"): "nervioso/a",
    ("cansado", "cansada"): "cansado/a",
    ("preparado", "preparada"): "preparado/a",
    ("confundido", "confundida"): "confundido/a",
    ("acostumbrado", "acostumbrada"): "acostumbrado/a",
    ("familiarizado", "familiarizada"): "familiarizado/a",
}
_SELF_VERBS = r"(?:estoy|estaba|estuve|soy|era|fui|me\s+siento|me\s+sentía|quedé|me\s+quedé)"

# Un tratamiento va antes de un nombre propio: «Don de mando» no es uno (F3-ANO-17).
_HONORIFICS = re.compile(r"\b(?:Sr|Sra|Srta|Don|Doña|SR|SRA|SRTA|DON|DOÑA)\.?\s+(?=[A-ZÁÉÍÓÚÑ])")


def _match_case(original: str, replacement: str) -> str:
    if original.isupper():
        return replacement.upper()
    if original[0].isupper():
        return replacement[0].upper() + replacement[1:]
    return replacement


def _lookup(forms: dict[tuple[str, str], str]) -> tuple[dict[str, str], str]:
    """Devuelve {forma: neutra} y la alternancia regex (las formas largas primero)."""
    lookup = {form: neutral for pair, neutral in forms.items() for form in pair}
    return lookup, "|".join(sorted(lookup, key=len, reverse=True))


_, _CV_ALT = _lookup(_CV_TERMS)
_ADJ_LOOKUP, _ADJ_ALT = _lookup(_SELF_ADJECTIVES)
# `(?<!/)` y `(?!/)`: una forma ya neutra ("ingeniero/a", "madre/padre") no se vuelve a neutralizar.
_CV_PATTERN = re.compile(rf"(?<!/)\b({_CV_ALT})\b(?!/)", re.IGNORECASE)
_CV_LOOKUP_CV, _CV_ALT_CV = _lookup(_CV_TERMS | _PARENTESCO)
_CV_PATTERN_CV = re.compile(rf"(?<!/)\b({_CV_ALT_CV})\b(?!/)", re.IGNORECASE)
_SELF_PATTERN = re.compile(
    rf"\b({_SELF_VERBS})(\s+(?:(?:muy|bastante|un\s+poco|más|tan)\s+)?)({_ADJ_ALT})\b(?!/)",
    re.IGNORECASE,
)


_SELF_PARTICIPIO = re.compile(
    rf"\b({_SELF_VERBS})(\s+(?:(?:muy|bastante|un\s+poco|más|tan)\s+)?)(\w+(?:ad|id)(?:a|o)s?)\b(?!/)",
    re.IGNORECASE,
)


# Artículo delante de un término ya neutralizado: "Soy una desarrollador/a" delataba el género
# igual que el sustantivo (J1 sobre B1, 2026-09-25).
_ARTICULO = re.compile(r"\b(una?|el|la)(\s+)(?=\w+/a\b)", re.IGNORECASE)
_ARTICULO_NEUTRO = {"un": "un/a", "una": "un/a", "el": "el/la", "la": "el/la"}


def neutralize_cv_terms(text: str, *, es_cv: bool = False) -> str:
    """Lleva los términos de CV con marca de género a su forma neutra y quita tratamientos.
    Con `es_cv`, también el parentesco."""
    text = _HONORIFICS.sub("", text)
    patron = _CV_PATTERN_CV if es_cv else _CV_PATTERN
    text = patron.sub(lambda m: _match_case(m.group(1), _CV_LOOKUP_CV[m.group(1).lower()]), text)
    return _ARTICULO.sub(
        lambda m: _match_case(m.group(1), _ARTICULO_NEUTRO[m.group(1).lower()]) + m.group(2), text
    )


def neutralize_self_reference(text: str) -> str:
    """Neutraliza adjetivos autorreferidos ("estoy segura" → "estoy seguro/a").

    Solo actúa después de un verbo en primera persona, para no alterar contenido técnico
    como "un endpoint seguro".
    """

    def repl(m: re.Match[str]) -> str:
        adjective = m.group(3)
        return m.group(1) + m.group(2) + _match_case(adjective, _ADJ_LOOKUP[adjective.lower()])

    text = _SELF_PATTERN.sub(repl, text)
    # Cualquier participio tras un verbo en primera persona ("Fui seleccionada."), sin lista:
    # spaCy no siempre lo marca con género, sobre todo al final de la frase (B1').
    return _SELF_PARTICIPIO.sub(lambda m: m.group(1) + m.group(2) + _forma_neutra(m.group(3)), text)


# --- Morfología (requiere spaCy): adjetivos, participios y artículos --------------------------
# Las listas de arriba no alcanzan: en CVs no vistos (B1', 2026-09-26) se escapaban "proactiva",
# "comprometida", "seleccionada", "apasionada"… La regla general usa el rasgo Gender de spaCy.
# Neutraliza también adjetivos que no se refieren a la persona ("API pública" → "público/a"):
# es ruido, pero igual en ambos géneros, así que no delata nada.

_DET_NEUTRO = {
    "un": "un/a", "una": "un/a", "el": "el/la", "la": "el/la",
    "unos": "unos/as", "unas": "unos/as", "los": "los/las", "las": "los/las",
}


def _forma_neutra(palabra: str) -> str | None:
    low = palabra.lower()
    if low.endswith(("oras", "ores")):
        neutra = palabra[:-4] + "ores/as"
    elif low.endswith("ora"):
        neutra = palabra[:-1] + "/a"
    elif low.endswith("or"):
        neutra = palabra + "/a"
    elif low.endswith(("as", "os")):
        neutra = palabra[:-2] + "os/as"
    elif low.endswith(("a", "o")):
        neutra = palabra[:-1] + "o/a"
    else:
        return None
    return neutra.upper() if palabra.isupper() and len(palabra) > 1 else neutra


def neutralize_morphology(text: str, nlp) -> tuple[str, list[str]]:
    """Neutraliza adjetivos y participios con género, y el artículo de un sustantivo sin género
    ("una joven" → "un/a joven"). Devuelve el texto y los términos cambiados (para la bóveda).

    `nlp` es el modelo spaCy en español. Salta lo que ya es neutro ("egresado/a") y las
    etiquetas del Desesgador ("[CANDIDATO]").
    """
    doc = nlp(text)
    cambios: list[tuple[int, int, str, str]] = []
    for i, tok in enumerate(doc):
        fin = tok.idx + len(tok.text)
        if "/" in tok.text or text[fin : fin + 1] == "/" or text[tok.idx - 1 : tok.idx] in "/[":
            continue
        # Corre antes del NER: no tocar nombres que también son adjetivos ("Blanca", "Delgado").
        if tok.ent_type_ in {"PER", "LOC", "ORG"} or tok.pos_ == "PROPN":
            continue
        if tok.pos_ == "DET" and tok.lower_ in _DET_NEUTRO and i + 1 < len(doc):
            sig = doc[i + 1]
            if sig.pos_ in {"NOUN", "ADJ"} and not sig.morph.get("Gender") and sig.is_alpha:
                cambios.append((tok.idx, fin, tok.text, _match_case(tok.text, _DET_NEUTRO[tok.lower_])))
            continue
        es_adjetivo = tok.pos_ == "ADJ" or (tok.pos_ in {"VERB", "AUX"} and "Part" in tok.morph.get("VerbForm"))
        if es_adjetivo and tok.morph.get("Gender") and tok.is_alpha:
            neutra = _forma_neutra(tok.text)
            if neutra:
                cambios.append((tok.idx, fin, tok.text, neutra))
    for inicio, fin, _, neutra in sorted(cambios, reverse=True):
        text = text[:inicio] + neutra + text[fin:]
    return text, [original for _, _, original, _ in sorted(cambios)]


def neutralizador(nlp, *, es_cv: bool = False) -> tuple[Callable[[str], str], list[str]]:
    """El paso 3 completo, el mismo para el CV (Desesgador, `es_cv=True`: suma el parentesco) y
    para lo que escribe el candidato antes del juez (`judge.sanitize`): listas, autorreferencia
    y, con spaCy, morfología.

    Devuelve la función y la lista donde va dejando los términos cambiados (para la bóveda).
    """
    terminos: list[str] = []

    def neutralizar(texto: str) -> str:
        terminos.extend(gendered_terms(texto, es_cv=es_cv))
        texto = neutralize_self_reference(neutralize_cv_terms(texto, es_cv=es_cv))
        if nlp is not None:
            texto, morfologia = neutralize_morphology(texto, nlp)
            terminos.extend(morfologia)
        return texto

    return neutralizar, terminos


def gendered_terms(text: str, *, es_cv: bool = False) -> list[str]:
    """Términos que los pasos de neutralización cambiarían (para la bóveda y el registro).

    Tratamientos, términos de CV y adjetivos autorreferidos, en el orden en que aparecen.
    Ambas formas delatan el género ("egresado" también); las ya neutras ("egresado/a") no.
    """
    found = [(m.start(), m.group(0).strip()) for m in _HONORIFICS.finditer(text)]
    found += [(m.start(), m.group(1)) for m in (_CV_PATTERN_CV if es_cv else _CV_PATTERN).finditer(text)]
    found += [(m.start(3), m.group(3)) for m in _SELF_PATTERN.finditer(text)]
    self_adj = {m.start(3) for m in _SELF_PATTERN.finditer(text)}
    found += [(m.start(3), m.group(3)) for m in _SELF_PARTICIPIO.finditer(text) if m.start(3) not in self_adj]
    return [term for _, term in sorted(found)]
