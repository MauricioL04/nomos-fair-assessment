"""Pasos 1 y 2 del Desesgador: detección local de datos personales y reemplazo por etiquetas.

Corre en local, sin LLM ni internet: el CV crudo nunca sale a una API externa.
Usa Presidio + spaCy (español) si están instalados (`pip install -e ".[nlp]"` y
`python -m spacy download es_core_news_lg`) y siempre aplica las listas peruanas.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cache

from nomos.debias.determinista import es_encabezado
from nomos.debias.lexicons import (
    INSTITUTION_PREFIX,
    PLACEHOLDERS,
    _strip_accents,
    load,
    replace_lexicon_terms,
)

# Patrones que no dependen del NER.
_REGEX_ENTITIES: list[tuple[str, re.Pattern[str]]] = [
    ("[CORREO]", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
    # Correo ofuscado: «nombre [at] gmail [dot] com», «(arroba)», «arroba … punto …» (F3-ANO-18).
    ("[CORREO]", re.compile(
        r"(?i)\b[\w.+-]+\s*(?:\[at\]|\(at\)|\(arroba\)|\s+arroba\s+)\s*[\w-]+"
        r"\s*(?:\[dot\]|\(dot\)|\.|\s+punto\s+)\s*\w+")),
    # Perfiles personales, con o sin esquema (F3-ANO-13): el usuario del enlace suele ser el
    # nombre. Cualquier otra URL se tapa solo en el CV (`_SOLO_CV`).
    ("[URL_PERFIL]", re.compile(
        r"(?i)\b(?:https?://)?(?:www\.)?(?:[\w.-]+\.(?:github|gitlab)\.io\b\S*"
        r"|(?:linkedin\.com|github\.com|gitlab\.com|bitbucket\.org|behance\.net|dribbble\.com"
        r"|medium\.com)/\S+)"
        r"|(?<![\w/-])/?in/[\w-]+")),
    # Documento con sus rótulos habituales (F3-ANO-02): «DNI N° …», «Doc. identidad: …»,
    # «Carné de extranjería …» y «PTP» (además delatan la nacionalidad: se tapan con el rótulo),
    # «CE: …», «Pasaporte: AB1234567». El número admite espacios o guion («DNI 45 678 912»).
    # «Documento» sin «identidad» no es rótulo: «Documento 12345678 de la API» queda.
    ("[DNI]", re.compile(
        r"(?i)\b(?:D\.?N\.?I\.?|doc(?:umento|\.)?(?:\s+nacional)?\s+(?:de\s+)?identidad"
        r"|carn[eé]t?\s+de\s+extranjer[ií]a|C\.?E\.?|PTP|pasaporte|passport)"
        r"\s*(?:N[°ºo.]*\s*)?:?\s*[A-Z]{0,2}\d(?:[ -]?\d){6,11}\b")),
    # Celular con o sin prefijo pegado («+51987654321», «(+51) 981…», «987.654.321») y cualquier
    # número tras un rótulo de teléfono, también en inglés (F3-ANO-01).
    ("[TELEFONO]", re.compile(r"(?<!\w)(?:\(?\+?51\)?[\s-]?)?9\d{2}[\s.-]?\d{3}[\s.-]?\d{3}(?!\d)")),
    ("[TELEFONO]", re.compile(
        r"(?i)\b(?:tel[eé]fonos?|telf?|tlf|fijo|celular|cel|m[oó]vil|whatsapp|phone|mobile|cell)"
        r"\.?[ \t]*:?[ \t]*\+?\(?\d[\d \t().-]{5,}\d")),  # sin cruzar de línea
    # Rótulo completo o abreviado («F. Nac.», «Fecha nac.:», «Nacimiento:»), en inglés, «Nacida el
    # 12…» (el participio delata el género) o «Nacido en Puno» (F3-ANO-12): se borra la línea.
    # «nacido en el ciclo» no es un dato.
    ("[FECHA_NACIMIENTO]", re.compile(
        r"(?i)\b(?:(?:lugar\s+y\s+)?fecha\s+de\s+nacimiento|nacimiento\s*:"
        r"|f(?:echa)?\.?\s*(?:de\s+)?nac(?:imiento|\.|(?=\s*:))"
        r"|date\s+of\s+birth|birth\s*date|d\.?o\.?b\.?(?=\s*:)"
        r"|\bnac\.(?=\s*:)"
        r"|(?:nacid[oa]|nac[ií])\s+(?:el\s+\d|(?-i:en\s+[A-ZÁÉÍÓÚÑ])))\s*:?\s*[^\n]+")),
    # Solo edad explícita: "10 años de experiencia" o "Tengo 10 años programando" se conservan.
    ("[EDAD]", re.compile(
        r"(?i)\b(?:edad|age)\s*:?\s*\d{2}(?:\s+(?:años|years))?\b|\b\d{2}\s+años\s+de\s+edad\b"
        r"|\btengo\s+\d{2}\s+años(?=\s*(?:[.,;)]|$|y\b))")),
    # Campos personales de los CVs peruanos tradicionales: se borra el campo entero. El valor
    # delata el género ("Soltera", "Peruana") y el estado civil es un dato sensible (B1').
    ("[NACIONALIDAD]", re.compile(r"(?i)\b(?:nacionalidad|nationality)\s*:\s*[^\n]+")),
    ("[ESTADO_CIVIL]", re.compile(r"(?i)\b(?:estado\s+civil|marital\s+status)\s*:\s*[^\n]+")),
    ("[SEXO]", re.compile(r"(?i)\b(?:sexo|g[ée]nero|sex|gender)\s*:\s*[^\n]+")),
]

# Solo en el CV: en lo que escribe el candidato durante el ejercicio estos patrones rompen texto
# técnico («https://api.example.com/orders», «candidato: dict = {}», «return a @ b.T»).
_SOLO_CV: list[tuple[str, re.Pattern[str]]] = [
    # Rótulos de nombre al inicio de línea o tras «|»/«·»: «POSTULANTE: …» dejaba el nombre en el
    # texto limpio de B1″ (gemelos, P1.21); también en inglés. En el chat, `nombre: str` es código.
    ("[CANDIDATO]", re.compile(
        r"(?im)(?:^|(?<=[|·]))[ \t]*(?:nombres?(?:\s+y\s+apellidos)?|apellidos(?:\s+y\s+nombres)?"
        r"|nombre\s+completo|postulante|candidat[oa]|full\s+name|name)\s*:\s*[^\n]+")),
    # Correo ofuscado: «[arroba]», «(at)» o «@» con espacios; «at»/«arroba» sueltos solo si después
    # viene «dot»/«punto» (con espacios o entre corchetes): «Engineer at Globant. Built» no es correo.
    ("[CORREO]", re.compile(
        r"(?i)\b[\w.+-]+\s*(?:\[at\]|\(at\)|\[arroba\]|\(arroba\)|@)\s*[\w-]+"
        r"\s*(?:\[dot\]|\(dot\)|\[punto\]|\.)\s*[a-z]{2,}\b"
        r"|\b[\w.+-]+\s+(?:at|arroba)\s+[\w-]+"
        r"(?:\s+(?:dot|punto)\s+|\s*(?:\[dot\]|\(dot\)|\[punto\])\s*)[a-z]{2,}\b")),
    # Una URL en un CV casi nunca es información técnica (dominio propio: «www.nayeli.dev»). Sin
    # esquema, solo dominios en minúscula con TLD conocido («kaggle.com/nayelihq»): «Node.js/Express»
    # o «ASP.NET/Core» son tecnologías. También «nayeli.netlify.app», «nayeli.dev», blogspot y
    # «@usuario» tras el rótulo de una red social («@RestController» queda). F3-ANO-13.
    ("[URL_PERFIL]", re.compile(
        r"(?i)\b(?:https?://|www\.)\S+"
        r"|(?-i:\b(?:[a-z0-9-]+\.)+(?:com|pe|org|net|io|dev|app|me|co|to|edu|gob|ai|xyz)/\S+)"
        r"|\b[\w-]+\.(?:netlify|vercel)\.app\b\S*|\b[\w.-]+\.blogspot\.com\b\S*"
        r"|(?-i:\b[\w-]+\.(?:dev|me|page|site)\b)"
        r"|\b(?:github|gitlab|x|twitter|instagram|linkedin|telegram|tiktok|threads)\s*:?\s*@[\w.-]{2,}")),
]

# Primera línea del CV = nombre, aunque el NER no lo reconozca (en mayúsculas o con apellidos
# que no están en ninguna lista, como "Inquilla" en B1'). Se descarta si parece un título.
_PALABRA_NOMBRE = r"[A-ZÁÉÍÓÚÑÜ][A-Za-zÁÉÍÓÚÑÜáéíóúñü'’-]*"
_LINEA_NOMBRE = re.compile(
    # Con tratamiento opcional delante ("Srta. MARICIELO …"): se tapa junto con el nombre.
    r"^(\s*)((?:(?:Sr|Sra|Srta|Don|Doña|Dr|Dra|Ing)\.?\s+)?"
    rf"{_PALABRA_NOMBRE}(?:\s+(?:(?:de|del|de\s+la|de\s+los|y|DE|DEL|DE\s+LA|DE\s+LOS|Y)\s+)?"
    rf"{_PALABRA_NOMBRE}){{1,5}})"
    r"(\s*(?:[|·,–—]|\s-\s|$))",
)
_NO_ES_NOMBRE = {
    "curriculum", "vitae", "hoja", "vida", "cv", "perfil", "resumen", "datos", "personales",
    "desarrollador", "desarrolladora", "ingeniero", "ingeniera", "analista", "programador",
    "programadora", "backend", "frontend", "fullstack", "full", "stack", "junior", "developer",
    "software", "sistemas", "practicante", "estudiante", "egresado", "egresada",
}

_PRESIDIO_ENTITIES = {"PERSON": "[CANDIDATO]", "LOCATION": "[UBICACION]"}
# Etiquetas de nombres y lugares (NER y listas). En el texto final quedan todas como
# [CANDIDATO] ("dato que identifica al candidato"): ver el final de `redact`.
_ENTIDAD = re.compile(r"\[(?:CANDIDATO|APELLIDO|UBICACION|DISTRITO|UNIVERSIDAD)\]")
_TRATAMIENTO_Y_NOMBRE = re.compile(
    r"\b(?:Sr|Sra|Srta|Dr|Dra|Ing|Lic|Licda?|Mg|Mag|Prof|Abg|Arq|Econ|Don|Doña)\.?[ \t]+"
    r"(?:[A-ZÁÉÍÓÚÑÜ][\wáéíóúñü'’-]*[ \t]+)*\[CANDIDATO\]"
)
_RACHA = re.compile(r"\[CANDIDATO\](?:[ \t,()–-]*\[CANDIDATO\])+\)?")


@dataclass
class Redaction:
    text: str
    removed: list[tuple[str, str]] = field(default_factory=list)  # (etiqueta, texto original)
    # Lo que de `removed` tapó solo el NER: puede ser un nombre o una tecnología ("Rust").
    ner: list[tuple[str, str]] = field(default_factory=list)


@cache
def _analyzer():
    """Motor de Presidio en español, o None si el extra `nlp` no está instalado."""
    try:
        from presidio_analyzer import AnalyzerEngine
        from presidio_analyzer.nlp_engine import NlpEngineProvider
    except ImportError:
        return None
    provider = NlpEngineProvider(
        nlp_configuration={
            "nlp_engine_name": "spacy",
            "models": [{"lang_code": "es", "model_name": "es_core_news_lg"}],
        }
    )
    return AnalyzerEngine(nlp_engine=provider.create_engine(), supported_languages=["es"])


def ner_available() -> bool:
    """True si el NER (Presidio + spaCy) está instalado; lo carga la primera vez (~800 MB)."""
    return _analyzer() is not None


@cache
def _no_redactar() -> frozenset[str]:
    """Lista propia más el diccionario de tecnologías: JPA, Hibernate, Retrofit, Blazor… se
    tomaban por personas o lugares (B1')."""
    terminos = [*load("no_redactar_ner.txt"), *load("tecnologias.txt")]
    return frozenset(_strip_accents(t).lower() for t in terminos)


def spacy_es():
    """El modelo spaCy en español que usa el NER, o None si no está instalado."""
    analyzer = _analyzer()
    return analyzer.nlp_engine.nlp["es"] if analyzer is not None else None


# Títulos del documento: el nombre va en la línea siguiente. Títulos de sección que `es_encabezado`
# no conoce (en cualquier caja): no son un nombre.
_TITULO_DOCUMENTO = {"hoja de vida", "curriculum vitae", "curriculum", "cv", "datos personales",
                     "informacion personal", "resume", "personal information", "contacto",
                     "contactar", "contact", "referencias", "references"}
_TITULO_SECCION = {"objetivo profesional", "objetivo", "mis proyectos", "about me", "sobre mi",
                   "acerca de mi"}


def _redactar_cabecera(text: str, minusculas: bool = False) -> tuple[str, list[tuple[str, str]]]:
    """Si la primera línea no vacía es un nombre propio (2 a 6 palabras con mayúscula), la tapa."""
    lineas = text.split("\n")
    for i, linea in enumerate(lineas):
        if not linea.strip():
            continue
        # Un encabezado de sección no es un nombre (F3-ANO-09): pasa cuando el nombre está en el
        # encabezado de Word o en una imagen. En un CV (`minusculas`), una línea en minúsculas se
        # prueba como título (F3-ANO-15; `title()` no cambia los índices); en un mensaje del
        # candidato no: «primera pregunta» no es un nombre.
        clave = _strip_accents(linea).lower().strip(" \t:|-–—=#*_")
        if clave in _TITULO_DOCUMENTO:  # «Hoja de vida\nYULISA …»: el nombre va en la siguiente
            continue
        if es_encabezado(linea) or clave in _TITULO_SECCION:
            return text, []
        m = _LINEA_NOMBRE.match(linea.title() if minusculas and linea.islower() else linea)
        if m is None:
            return text, []
        nombre = linea[m.start(2) : m.end(2)]
        palabras = {_strip_accents(p).lower() for p in re.findall(r"[\wÁÉÍÓÚÑÜáéíóúñü]+", nombre)}
        if palabras & (_NO_ES_NOMBRE | _no_redactar()):
            return text, []
        lineas[i] = linea[: m.start(2)] + "[CANDIDATO]" + linea[m.end(2) :]
        return "\n".join(lineas), [("[CANDIDATO]", nombre)]
    return text, []


def _falso_positivo(entity_type: str, span_text: str, tokens) -> bool:
    """Detecciones del NER que no son datos personales (vistas en CVs reales de prueba).

    - Términos de `no_redactar_ner.txt`: herramientas ("pytest" como lugar) y verbos en
      primera persona ("Programo" como lugar).
    - Spans formados solo por verbos ("Construí" como persona).
    - Una sola palabra que spaCy etiqueta como sustantivo común ("Tablero", "Bolsa", "App" a
      inicio de frase): un nombre de pila suelto sale como nombre propio (PROPN).
    - Un lugar de una sola palabra en minúsculas: los topónimos se escriben con mayúscula.
    Las personas en minúsculas no se descartan: preferimos borrar de más que dejar un nombre.
    """
    if _strip_accents(span_text).lower() in _no_redactar():
        return True
    # Varias tecnologías juntas («Rust y Gin», «Grafana, Prometheus»), F3-ANO-07.
    partes = [p for p in re.split(r"\s*(?:,|/|\by\b|\be\b)\s*", _strip_accents(span_text).lower()) if p]
    if len(partes) > 1 and all(p in _no_redactar() for p in partes):
        return True
    if tokens and all(t.pos_ in {"VERB", "AUX"} for t in tokens):
        return True
    if len(tokens) == 1 and tokens[0].pos_ == "NOUN":
        return True
    return entity_type == "LOCATION" and " " not in span_text and span_text.islower()


def _sigue_forma_neutra(text: str, fin: int) -> bool:
    """¿Justo después del span viene «/a», «/as», «/la»…? Es una forma que neutralizó el paso 3
    («Enfocado/a»), no un nombre: tapar «Enfocado» dejaba «[CANDIDATO]/a» solo en el CV de la
    mujer (gemelos de B1″, P1.21)."""
    return re.match(r"/(?:a|as|la|las|padre)\b", text[fin:]) is not None


_ETIQUETA = re.compile(r"\[[A-Z_]+\]")


def _sin_etiquetas(text: str, inicio: int, fin: int) -> list[tuple[int, int]]:
    """El tramo del NER sin las etiquetas que ya puso el Desesgador: «[FECHA_NACIMIENTO]» tomado
    por persona quedaba «[[CANDIDATO]]». Lo que queda fuera de las etiquetas se sigue tapando."""
    tramos, desde = [], inicio
    for m in _ETIQUETA.finditer(text):
        if m.end() <= inicio or m.start() >= fin:
            continue
        tramos.append((desde, max(desde, m.start())))
        desde = max(desde, m.end())
    tramos.append((desde, fin))
    out = []
    for a, b in tramos:
        while a < b and not text[a].isalnum():
            a += 1
        while b > a and not text[b - 1].isalnum():
            b -= 1
        if a < b:
            out.append((a, b))
    return out


def _presidio_redact(text: str) -> tuple[str, list[tuple[str, str]]]:
    analyzer = _analyzer()
    if analyzer is None:
        return text, []
    artifacts = analyzer.nlp_engine.process_text(text, "es")
    results = analyzer.analyze(
        text=text, language="es", entities=list(_PRESIDIO_ENTITIES), nlp_artifacts=artifacts
    )
    doc = artifacts.tokens
    tramos = [(i, f, r.entity_type) for r in results for a, b in _sin_etiquetas(text, r.start, r.end)
              for i, f in _por_linea(text, a, b)]
    tramos = [
        (i, f, tipo) for i, f, tipo in tramos
        if not _sigue_forma_neutra(text, f) and not _falso_positivo(
            tipo, text[i:f], doc.char_span(i, f, alignment_mode="expand") or [],
        )
    ]
    removed = []
    for inicio, fin, tipo in sorted(tramos, reverse=True):
        label = _PRESIDIO_ENTITIES[tipo]
        removed.append((label, text[inicio:fin]))
        text = text[:inicio] + label + text[fin:]
    return text, removed


def _por_linea(text: str, inicio: int, fin: int) -> list[tuple[int, int]]:
    """Una entidad del NER partida por línea. spaCy a veces une líneas de un CV en una sola
    entidad («Rust\\nPython\\nActix Web\\nLanguages», o el nombre con el título de la línea
    siguiente) y eso dependía del apellido: con uno andino se perdía el título (gemelos de origen
    en B1″, P1.21). Falla cerrado: una línea se descarta solo si es un encabezado o si todas sus
    palabras son técnicas (`_no_redactar`); cualquier otra se tapa entera."""
    if "\n" not in text[inicio:fin]:
        return [(inicio, fin)]
    tramos = []
    for m in re.finditer(r"[^\n]+", text[inicio:fin]):
        pieza = m.group(0).strip()
        clave = _strip_accents(pieza).lower()
        palabras = re.findall(r"[^\W_]+(?:[.#+][^\W_]+)*[#+]*", clave)
        tecnica = clave in _no_redactar() or (palabras and all(p in _no_redactar() for p in palabras))
        if not pieza or es_encabezado(pieza) or tecnica:
            continue
        i = inicio + m.start() + m.group(0).index(pieza)
        tramos.append((i, i + len(pieza)))
    return tramos


_NO_TAPAR = {"nombres", "nombre", "apellidos", "completo", "srta", "sra", "don", "doña", "dra", "ing"}


def terminos_de_boveda(boveda: list[tuple[str, str]]) -> list[str]:
    """Nombre (palabra por palabra), apellidos y universidad del candidato, tomados de la bóveda.

    Sirven para tapar lo que el propio candidato escribe ("Soy Nayeli y…", "pueden llamarme
    Rosa"): un nombre suelto el NER no lo reconoce, pero el orquestador ya lo conoce.
    """
    terminos: set[str] = set()
    for etiqueta, original in boveda:
        if etiqueta in {"[CANDIDATO]", "[APELLIDO]"}:
            terminos.update(
                w for w in re.findall(r"[^\W\d_]+", original)
                if len(w) >= 3 and w.lower() not in _NO_TAPAR and w[0].isupper()
            )
        elif etiqueta in {"[UNIVERSIDAD]", "[IDENTIDAD_ETNICA]", "[IDENTIDAD_GENERO]"}:
            terminos.add(original.strip())
    return sorted(terminos, key=len, reverse=True)


def coincidencias_sin_tildes(texto: str, pattern: re.Pattern) -> list[tuple[int, int]]:
    """Proyecta cada coincidencia a índices originales, incluso si NFD cambia longitud."""
    if not pattern.search(_strip_accents(texto)):
        return []
    partes = [_strip_accents(c) for c in texto]
    indices = [i for i, parte in enumerate(partes) for _ in parte]
    encontrados = []
    for match in pattern.finditer("".join(partes)):
        inicio, fin = indices[match.start()], indices[match.end() - 1] + 1
        while fin < len(texto) and not partes[fin]:
            fin += 1  # marcas combinantes sin carácter precompuesto
        encontrados.append((inicio, fin))
    return encontrados


# Borde de palabra, o de camelCase: minúscula antes y mayúscula al empezar ("totalQuispe"), o
# mayúscula después ("QuispeTotal"). El guion bajo ya separa (snake_case).
_INICIO = r"(?:(?<![^\W_])|(?<=(?-i:[a-z]))(?=(?-i:[A-Z])))"
_FIN = r"(?:(?![^\W_])|(?=(?-i:[A-Z])))"


def tapar_conocidos(texto: str, terminos: list[str]) -> str:
    """Reemplaza conocidos sin distinguir tildes, también dentro de identificadores
    (camelCase, snake_case); correos se eliminan completos primero."""
    texto = unicodedata.normalize("NFC", texto)
    texto = _REGEX_ENTITIES[0][1].sub("[CORREO]", texto)
    for t in terminos:
        if not t.strip():
            continue
        pattern = re.compile(rf"{_INICIO}{re.escape(_strip_accents(t))}{_FIN}", re.IGNORECASE)
        for inicio, fin in reversed(coincidencias_sin_tildes(texto, pattern)):
            texto = texto[:inicio] + "[CANDIDATO]" + texto[fin:]
    return texto


# DNI escrito sin «DNI» delante (F3-API-04): 8 dígitos sueltos. No es un DNI si va pegado a una
# palabra, a un monto («S/ 12345678», «12345678.50»), a un identificador («12345678-aaaa») o a
# más dígitos (timestamps), si es una fecha AAAAMMDD o si es redondo (4+ ceros al final).
# «:» no excluye («documento:45678912», `{"dni":45678912}`). Límites conocidos: «nº45678912»
# (º cuenta como letra) y «nro/45678912» (por «S/») quedan a la vista.
_DNI_SUELTO = re.compile(r"(?<![\w.,/$-])(?<![$/]\s)\d{8}(?!\w|[.,/-]\w)")
_FECHA_AAAAMMDD = re.compile(r"(?:19|20)\d\d(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])")


def tapar_dni_suelto(texto: str) -> str:
    """Tapa con [DNI] los números de 8 dígitos sueltos (solo para la vista del evaluador)."""
    # ponytail: heurística; un DNI que parezca fecha o termine en 0000 queda a la vista.
    def tapar(m: re.Match) -> str:
        n = m.group(0)
        return n if _FECHA_AAAAMMDD.fullmatch(n) or n.endswith("0000") else "[DNI]"

    return _DNI_SUELTO.sub(tapar, texto)


def redact(
    text: str, *, use_ner: bool = True, neutralizar: Callable[[str], str] | None = None,
    es_cv: bool = False,
) -> Redaction:
    """Quita datos personales y devuelve el texto con etiquetas más lo que se borró.

    `neutralizar` (el paso 3 del Desesgador) corre después de los campos y la línea del nombre
    y ANTES del NER, para que el NER vea el mismo texto sea cual sea el género. `es_cv`: además
    los patrones de `_SOLO_CV`, la sigla «UP» y el nombre en minúsculas en la primera línea; nada
    de eso se aplica a los mensajes del candidato (`judge.sanitize`).
    """
    removed: list[tuple[str, str]] = []
    ner: list[tuple[str, str]] = []

    for label, pattern in _REGEX_ENTITIES + (_SOLO_CV if es_cv else []):
        removed.extend((label, m.group(0)) for m in pattern.finditer(text))
        text = pattern.sub(label, text)

    text, found = _redactar_cabecera(text, minusculas=es_cv)
    removed.extend(found)

    # Instituciones antes de neutralizar: «Peruana» forma parte del nombre propio,
    # y cambiarla a «Peruano/a» impediría reconocer la institución en el lexicón.
    # También van antes del NER para que no queden etiquetadas como [UBICACION].
    # Apellidos y distritos van DESPUÉS: con los apellidos ya tapados el NER no reconocía
    # algunos nombres de pila ("Carmen [APELLIDO] [APELLIDO]" quedaba con "Carmen" a la vista),
    # y eso pasaba más con nombres de mujer (J1 sobre B1, 2026-09-25).
    antes_del_ner = ["universidades_peru.txt"]
    for lexicon in antes_del_ner:
        text, found = replace_lexicon_terms(text, lexicon, es_cv=es_cv)
        removed.extend((PLACEHOLDERS[lexicon], term) for term in found)

    if neutralizar is not None:
        text = neutralizar(text)

    if use_ner:
        text, ner = _presidio_redact(text)
        removed.extend(ner)

    for lexicon in (lx for lx in PLACEHOLDERS if lx not in antes_del_ner):
        text, found = replace_lexicon_terms(text, lexicon)
        removed.extend((PLACEHOLDERS[lexicon], term) for term in found)

    # Un nombre completo queda como un solo [CANDIDATO]. Si no, la etiqueta delata el origen:
    # "Quispe Mamani" (en la lista peruana) quedaba [APELLIDO] [APELLIDO] y "Fernández" (solo
    # lo ve el NER) [CANDIDATO]; también se notaría cuántos nombres tenía. El registro
    # (`removed`) conserva el detalle.
    # Una sola etiqueta para nombres y lugares, y una racha de etiquetas seguidas queda en una.
    # El tipo de etiqueta delataba al candidato: muchos apellidos andinos son también topónimos
    # y el NER los marcaba [UBICACION] donde a un apellido hispano lo marcaba [CANDIDATO]; y un
    # distrito salía [DISTRITO] o [UBICACION] según las palabras vecinas (B1', 2026-09-26).
    # El registro (`removed`) conserva la etiqueta original.
    # También cubre bóvedas antiguas con nombres cortos: tapar_conocidos puede
    # dejar «Instituto [CANDIDATO]». El NER puede producir ese mismo fragmento.
    text = re.sub(
        rf"{INSTITUTION_PREFIX}(?=\[(?:UNIVERSIDAD|CANDIDATO|UBICACION)\])", "", text,
        flags=re.IGNORECASE,
    )
    text = _ENTIDAD.sub("[CANDIDATO]", text)
    # Tratamiento y nombre de pila delante de un apellido ya tapado («Lic. Pedro [CANDIDATO]»).
    text = _TRATAMIENTO_Y_NOMBRE.sub("[CANDIDATO]", text)
    text = _RACHA.sub("[CANDIDATO]", text)

    return Redaction(text=text, removed=removed, ner=ner)
