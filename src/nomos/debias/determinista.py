"""Paso 4 del Desesgador sin LLM: del texto limpio al `PerfilNeutro` con reglas y un diccionario.

Alternativa a `rewrite.reescribir` para medir si el LLM hace falta (J1, variante B): ningún
proveedor externo recibe el CV, el resultado es reproducible y no cuesta. Lee las secciones
habituales de un CV (Habilidades, Proyectos, Experiencia, Formación) con o sin viñetas,
en línea ("HABILIDADES: …") o con encabezado propio ("## Habilidades", "Habilidades:").

Las tecnologías salen de `data/lexicons/tecnologias.txt`, una lista general que NO se ajusta a
B1. Las habilidades son los elementos de la sección Habilidades que no son tecnologías.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, date, datetime
from functools import cache

from nomos.debias.lexicons import _strip_accents, load
from nomos.debias.rewrite import PerfilNeutro, Proyecto

_SECCIONES = ("habilidades", "experiencia", "proyectos", "formacion", "resumen")
# Sinónimos habituales de cada sección (en minúsculas y sin tildes). Basta con que el encabezado
# EMPIECE por uno ("Skills & Tools", "3. Experiencia preprofesional y profesional").
_SINONIMOS = {
    "habilidades": ("habilidades tecnicas", "habilidades", "conocimientos tecnicos", "conocimientos",
                    "skills", "technical skills", "hard skills", "aptitudes", "competencias tecnicas",
                    "tecnologias", "herramientas", "lenguajes de programacion", "stack tecnologico",
                    "tech stack"),
    "experiencia": ("experiencia laboral", "experiencia profesional", "experiencia", "work experience",
                    "experience", "professional experience", "employment history",
                    "practicas preprofesionales", "practicas profesionales"),
    "proyectos": ("proyectos destacados", "proyectos personales", "proyectos", "projects",
                  "personal projects"),
    "formacion": ("formacion academica", "formacion", "educacion", "estudios", "education",
                  "grados", "academic background"),
    "resumen": ("perfil profesional", "perfil", "resumen", "sobre mi", "extracto", "summary"),
    # Secciones que no dan perfil técnico: cierran la anterior y van a "# Otros" en el Markdown.
    "otros": ("idiomas", "languages", "certificaciones", "certifications", "cursos", "logros",
              "premios", "reconocimientos", "honors", "referencias", "references", "voluntariado",
              "intereses", "hobbies", "actividades", "datos personales", "contacto", "contactar"),
}
_ALTERNATIVAS = sorted(
    ((s, clave) for clave, sins in _SINONIMOS.items() for s in sins), key=lambda p: -len(p[0])
)
# Adornos de encabezado: "## ", "I. ", "— X —", viñetas.
_ADORNO = re.compile(r"^[\s#>*•▸◦=_—–-]*(?:[ivxlc]+\.\s+|\d+\.\s+)?", re.IGNORECASE)
_ENCABEZADO = re.compile(r"^(" + "|".join(re.escape(s) for s, _ in _ALTERNATIVAS) + r")\b")
_VINETA = re.compile(r"^\s*(?:[-*•·➤✓▸◦]\s+)")
# Una línea por proyecto: una viñeta sin paréntesis no se pega a la siguiente (F3-ANO-06); la
# lista de tecnologías sí puede seguir en la línea de abajo («(React,\nNode.js)»).
_PROYECTO = re.compile(r"([^()\n]+?)\s*\(([^()]*)\)")
_MESES = re.compile(r"(\d+)\s*mes(?:es)?\b", re.IGNORECASE)
_ANIOS = re.compile(r"(\d+)\s*años?\b", re.IGNORECASE)
_NIVELES = {"basico", "intermedio", "avanzado", "experto", "nivel", "herramienta"}

# Rangos de fechas ("06.2024 – 04.2025", "marzo de 2024 - agosto de 2024", "Jan 2022 - Present"),
# sobre el texto en minúsculas y sin tildes.
_MES_A_NUM = {
    p: i for i, prefijos in enumerate(
        (("ene", "jan"), ("feb",), ("mar",), ("abr", "apr"), ("may",), ("jun",), ("jul",),
         ("ago", "aug"), ("set", "sep"), ("oct",), ("nov",), ("dic", "dec")), 1)
    for p in prefijos
}
_ANIO = r"(?:19|20)\d{2}"
_MM = r"(?:0?[1-9]|1[0-2])"


def _fecha(p: str) -> str:
    return (
        rf"(?:\b(?P<{p}nom>[a-z]{{3,10}})\.?\s+(?:del?\s+)?(?P<{p}a1>{_ANIO})"  # marzo de 2024
        rf"|(?P<{p}mm>{_MM})[./](?P<{p}a2>{_ANIO})"  # 06.2024, 01/2023
        rf"|(?P<{p}a3>{_ANIO})[./-](?P<{p}mm2>{_MM})(?!\d)"  # 2024-06
        rf"|(?P<{p}a4>{_ANIO})(?:-i{{1,2}}\b)?)"  # 2021, 2017-I (semestre)
    )


_RANGO = re.compile(
    _fecha("i") + r"\s*(?:[-–—]|\s(?:a|al|hasta|to|until)\s)\s*(?:" + _fecha("f")
    + r"|(?P<hoy>(?:a\s+)?la\s+fecha|actualidad|actualmente|actual|presente|present|hoy|now|current))"
)
# Líneas de estudios: sus fechas no son experiencia cuando el CV no tiene encabezados.
_ESTUDIOS = re.compile(
    r"universidad|instituto|bachiller|egresad|graduad|titulad|estudiante|ciclo|colegio|carrera"
    r"|maestri|university|college|degree|escuela|secundaria|primaria|school|\bi\.e\."
)
# Términos del diccionario que son también palabras comunes o nombres ("Ready to go", "Olva
# Express", "Ruby Mamani"): fuera de una sección técnica no se toman como tecnología.
_AMBIGUAS = {"go", "express", "angular", "spring", "swift", "ruby", "java"}
# La edad no es experiencia: "Tengo 25 años", "Edad: 25 años", "25 años de edad".
_EDAD = re.compile(r"\b(?:tengo|edad:?)\s*\d+\s*años?\b|\b\d+\s*años?\s+de\s+edad\b", re.IGNORECASE)


def _clave(texto: str) -> str:
    return _strip_accents(texto).lower().strip()


@cache
def _claves_tecnologias() -> frozenset[str]:
    return frozenset(_clave(t) for t in load("tecnologias.txt"))


def _parece_encabezado(linea: str) -> bool:
    """Línea corta sin punto final, en mayúsculas o que termina en ':' o va entre adornos.

    Sirve para cortar la sección actual ante un encabezado desconocido ("Reconocimientos",
    "Idiomas"): si no, sus líneas se sumaban a la sección anterior (B1', 2026-09-26).
    """
    limpia = linea.strip().strip("—–=_#-").strip()
    if not limpia or len(limpia.split()) > 4 or limpia.endswith((".", ",", ";")):
        return False
    if not re.search(r"[^\W\d_]{3}", limpia):  # "2018-I – 2023-II" es "mayúscula" y no es título
        return False
    # Ni las etiquetas del Desesgador ("[CANDIDATO]", "[CORREO] · [TELEFONO]") ni una tecnología
    # sola en mayúsculas ("SQL", "AWS") son títulos.
    if re.fullmatch(r"(?:\[[A-Z_]+\][\s·|,;–-]*)+", limpia) or _clave(limpia) in _claves_tecnologias():
        return False
    return (
        limpia.isupper() or limpia.endswith(":") or linea.strip().startswith(("#", "—", "="))
        or bool(re.match(r"^[IVXLC]+\.\s", limpia))
    )


def es_encabezado(linea: str) -> bool:
    """¿La línea es solo un encabezado de sección conocido (también de "otros", como Idiomas)?"""
    sin_adorno = _ADORNO.sub("", _strip_accents(linea)).lower().strip(" —–=_-:")
    return bool(_ENCABEZADO.match(sin_adorno)) and len(sin_adorno.split()) <= 5


def _clasificar(texto: str) -> list[tuple[str | None, str]]:
    """(sección, contenido) de cada línea, en orden. Un encabezado conocido da (sección, resto
    de la línea); lo que va antes del primer encabezado es (None, línea) y lo que va desde un
    encabezado desconocido o de "otros" (idiomas, voluntariado…) es ("otros", línea)."""
    out: list[tuple[str | None, str]] = []
    actual = None
    lineas = texto.splitlines()
    for i, linea in enumerate(lineas):
        if not linea.strip() or re.fullmatch(r"[\s=_—–-]+", linea):  # vacía o subrayado
            continue
        subrayada = i + 1 < len(lineas) and re.fullmatch(r"\s*[=_—–-]{3,}\s*", lineas[i + 1])
        # Título y contenido en la misma línea: "HABILIDADES: Python, …", "EDUCACIÓN | UNI …".
        titulo, sep, resto = (re.split(r"([:|])", linea, maxsplit=1) + ["", ""])[:3]
        sin_adorno = _ADORNO.sub("", _strip_accents(titulo)).lower().strip(" —–=_-")
        m = _ENCABEZADO.match(sin_adorno)
        # Encabezado: empieza por una palabra clave y es corto ("## Proyectos", "Skills & Tools",
        # "3. Experiencia preprofesional y profesional"), solo o seguido de ":"/"|" con el
        # contenido. "Experiencia en ventas de seguros durante dos años." no lo es.
        if m and len(sin_adorno.split()) <= 5 and (sep or not linea.strip().endswith((".", ",", ";"))):
            actual = dict(_ALTERNATIVAS)[m.group(1)]
            if actual == "otros":
                out.append(("otros", linea.strip()))
            else:
                out.append((actual, resto.strip(" —–=_")))
        elif (_parece_encabezado(linea) or (sep == "|" and _parece_encabezado(titulo))
              or subrayada):  # "Logros\n======"
            actual = "otros"
            out.append(("otros", linea.strip()))
        else:
            out.append((actual, _VINETA.sub("", linea).strip()))
    return out


def secciones(texto: str) -> dict[str, str]:
    """Texto de cada sección conocida; lo que va antes del primer encabezado se ignora, y un
    encabezado desconocido cierra la sección en curso."""
    out: dict[str, list[str]] = {}
    for clave, contenido in _clasificar(texto):
        if clave not in (None, "otros"):
            out.setdefault(clave, [])
            if contenido:
                out[clave].append(contenido)
    return {k: "\n".join(v) for k, v in out.items()}


_TITULOS = {"resumen": "Perfil", "experiencia": "Experiencia", "formacion": "Formación",
            "habilidades": "Habilidades", "proyectos": "Proyectos", None: "Otros"}


def a_markdown(texto: str) -> str:
    """CV en cualquier estructura → Markdown con secciones normalizadas, en orden fijo. Nada se
    pierde: lo que no es de una sección conocida (nombre, contacto, idiomas…) va a "# Otros"."""
    grupos: dict[str | None, list[str]] = {k: [] for k in _TITULOS}
    for clave, contenido in _clasificar(texto):
        if contenido:
            grupos[None if clave == "otros" else clave].append(contenido)
    return "\n\n".join(f"# {_TITULOS[k]}\n" + "\n".join(v) for k, v in grupos.items() if v) + "\n"


def _tecnologias_en(texto: str) -> list[str]:
    """Tecnologías del diccionario que aparecen en el texto, en orden de aparición."""
    clave = _clave(texto)
    encontradas = []
    for termino in load("tecnologias.txt"):
        t = _clave(termino)
        m = re.search(r"(?<![\w.#+])" + re.escape(t) + r"(?![\w#+])", clave)
        if m:
            encontradas.append((m.start(), termino))
    # Si una tecnología está contenida en otra en la misma posición ("GitHub" en "GitHub
    # Actions"), se queda la más larga.
    encontradas.sort(key=lambda par: (par[0], -len(par[1])))
    out, fin = [], -1
    for inicio, termino in encontradas:
        if inicio < fin:
            continue
        out.append(termino)
        fin = inicio + len(termino)
    return list(dict.fromkeys(out))


def _proyectos(texto: str) -> list[Proyecto]:
    """El resumen no copia texto libre del CV (F3-ANO-06): era el único canal abierto del perfil
    («club Women in Tech», «mi esposo», «comunidad shipiba»). A2 calza por tecnologías, así que
    el resumen las nombra y nada más."""
    proyectos = []
    for m in _PROYECTO.finditer(texto):
        if not m.group(1).strip(" .;:\n"):
            continue
        techs = [t.strip() for t in m.group(2).split(",") if t.strip() and not t.strip().startswith("[")]
        resumen = ("Proyecto con " + ", ".join(techs)) if techs else "Proyecto"
        proyectos.append(Proyecto(summary=resumen[:300], technologies=techs))
    return proyectos


def _meses(experiencia: str) -> int:
    experiencia = _EDAD.sub("", experiencia)
    meses = sum(int(n) for n in _MESES.findall(experiencia))
    meses += 12 * sum(int(n) for n in _ANIOS.findall(experiencia))
    return min(meses, 600)


def _meses_por_fechas(texto: str, hoy: date | None = None) -> int:
    """Meses cubiertos por los rangos de fechas del texto, sin contar dos veces los solapados.

    Un año sin mes va de enero (inicio) a diciembre (fin); "actualidad" y fechas futuras se
    cortan en `hoy`. Ambos extremos cuentan: "marzo 2024 - agosto 2024" son 6 meses.
    """
    hoy = hoy or datetime.now(UTC).date()
    tope = hoy.year * 12 + hoy.month - 1

    def indice(m: re.Match, p: str, mes_por_defecto: int) -> int:
        anio = int(m[f"{p}a1"] or m[f"{p}a2"] or m[f"{p}a3"] or m[f"{p}a4"])
        mes = m[f"{p}mm"] or m[f"{p}mm2"] or _MES_A_NUM.get((m[f"{p}nom"] or "")[:3])
        return anio * 12 + int(mes or mes_por_defecto) - 1

    tramos = sorted(
        (i, min(f, tope)) for m in _RANGO.finditer(_clave(texto))
        for i, f in [(indice(m, "i", 1), tope if m["hoy"] else indice(m, "f", 12))]
        if i <= min(f, tope)
    )
    meses, fin = 0, -1
    for inicio, final in tramos:  # unión de intervalos
        if final > fin:
            meses += final - max(inicio, fin + 1) + 1
            fin = final
    return min(meses, 600)


def perfil_determinista(texto_limpio: str, hoy: date | None = None) -> PerfilNeutro:
    s = secciones(texto_limpio)
    tecnicas = "\n".join(s.get(k, "") for k in ("habilidades", "proyectos", "experiencia"))
    # Respaldo para CV sin encabezados reconocibles: el diccionario sobre todo el texto, sin los
    # términos ambiguos. ponytail: aún puede tomar una tecnología citada fuera de contexto.
    tecnologias = _tecnologias_en(tecnicas) or [
        t for t in _tecnologias_en(texto_limpio) if _clave(t) not in _AMBIGUAS]
    # Sin rótulos internos ("Lenguajes: SQL, Python" → "SQL", "Python").
    elementos = re.sub(r"(?m)^[^:\n]{1,30}:\s*", "", s.get("habilidades", ""))
    habilidades = [
        h.strip(" .") for h in re.split(r"[,\n|;]", elementos)
        if h.strip(" .") and _clave(h.strip(" .")) not in _claves_tecnologias() | _NIVELES
        and not h.strip(" .").startswith("[")  # una etiqueta del Desesgador no es habilidad (F3-ANO-07)
    ]
    lineas = _clasificar(texto_limpio)
    meses = 0
    if "experiencia" in s:
        experiencia = s["experiencia"]
        meses = _meses(experiencia) or _meses_por_fechas(experiencia, hoy)
    elif all(clave is None for clave, _ in lineas):
        # Sin ninguna sección reconocida: rangos y "N meses" fuera de las líneas de estudios (sin
        # "N años", que suele ser la edad). Con secciones pero sin Experiencia, las fechas son de
        # estudios, proyectos u otros: no cuentan.
        experiencia = "\n".join(x for _, x in lineas if not _ESTUDIOS.search(_clave(x)))
        meses = min(sum(int(n) for n in _MESES.findall(experiencia)), 600) or _meses_por_fechas(
            experiencia, hoy)
    return PerfilNeutro(
        skills=list(dict.fromkeys(habilidades)),
        technologies=tecnologias,
        projects=_proyectos(s.get("proyectos", "")),
        experience_months=meses,
    )


def llm_determinista(messages: list[dict[str, str]]) -> str:
    """Misma firma que el LLM de `reescribir`: lee el texto limpio y responde el JSON del perfil."""
    texto = next(m["content"] for m in messages if m["role"] == "user")
    return json.dumps(perfil_determinista(texto).model_dump(), ensure_ascii=False)
