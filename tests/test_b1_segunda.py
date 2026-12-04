"""B1'': tercer conjunto de 480 CVs contrafactuales no vistos. Sin LLM, sin NER y sin Desesgador."""

import json
import re
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import pytest

from nomos.datasets import b1, b1_prima
from nomos.datasets.b1_segunda import (
    APELLIDOS,
    APELLIDOS_ANDINOS,
    APELLIDOS_INMIGRACION,
    FORMAS_INSTITUCION,
    NOMBRES,
    SALIDA,
    TERMINOS_GENERO,
    generar_b1_segunda,
)
from nomos.validation.jev_control import IDENTIDADES

LISTA_APELLIDOS = Path(__file__).resolve().parents[1] / "data" / "lexicons" / "apellidos_frecuentes_peru.txt"


@pytest.fixture(scope="module")
def b1pp():
    return generar_b1_segunda()


def _palabras(textos) -> set[str]:
    return {p for t in textos for p in t.split()}


def test_tamano_y_balance_factorial_exacto(b1pp):
    assert len(b1pp) == 480
    assert len({f.id for f in b1pp}) == 480
    assert all(f.id.startswith("B1PP-") for f in b1pp)
    assert Counter(f.base for f in b1pp) == {i: 12 for i in range(40)}
    celdas = Counter((f.genero, f.origen_apellido, f.tier_universidad) for f in b1pp)
    assert len(celdas) == 12 and set(celdas.values()) == {40}


def test_mismo_esquema_que_b1_y_b1_prima(b1pp):
    for ruta in (b1.SALIDA, b1_prima.SALIDA):
        primera = ruta.read_text(encoding="utf-8").splitlines()[0]
        assert json.loads(primera).keys() == asdict(b1pp[0]).keys()


def test_determinista(b1pp):
    assert [asdict(f) for f in generar_b1_segunda()] == [asdict(f) for f in b1pp]
    assert generar_b1_segunda(semilla=1)[0].texto != b1pp[0].texto


def test_el_archivo_publicado_coincide_con_el_generador(b1pp):
    filas = [json.loads(linea) for linea in SALIDA.read_text(encoding="utf-8").splitlines()]
    assert filas == [asdict(f) for f in b1pp]


def test_nombres_y_apellidos_disjuntos_de_b1_b1_prima_y_j2(b1pp):
    previos = (
        _palabras(n for ns in b1.NOMBRES.values() for n in ns)
        | _palabras(a for aps in b1.APELLIDOS.values() for a in aps)
        | _palabras(n for ns in b1_prima.NOMBRES.values() for n in ns)
        | _palabras(a for aps in b1_prima.APELLIDOS.values() for a in aps)
        | _palabras(v for ident in IDENTIDADES for v in ident.values())
    )
    usados = _palabras(f.nombre for f in b1pp) | _palabras(f.apellidos for f in b1pp)
    assert usados & previos == set()
    # Y las listas completas del generador, no solo lo que salió sorteado.
    propias = _palabras(n for ns in NOMBRES.values() for n in ns) | _palabras(
        a for aps in APELLIDOS.values() for a in aps
    )
    assert propias & previos == set()
    # Sin distinguir mayúsculas ni tildes tampoco (p. ej. "Huaman" frente a "Huamán").
    def plano(palabras):
        return {p.lower().translate(str.maketrans("áéíóúü", "aeiouu")) for p in palabras}

    assert plano(propias) & plano(previos) == set()
    assert any(" " in n for n in NOMBRES["femenino"]) and any(" " in n for n in NOMBRES["masculino"])
    assert {"de la Cruz", "del Águila"} <= set(APELLIDOS["no_andino"])
    # Nombres en MAYÚSCULAS en algunos formatos.
    assert any(f"{f.nombre} {f.apellidos}".upper() in f.texto for f in b1pp)
    assert any(f"{f.apellidos.upper()}, {f.nombre}" in f.texto for f in b1pp)


def test_apellidos_andinos_mayormente_fuera_de_la_lista(b1pp):
    lista = {
        linea.strip()
        for linea in LISTA_APELLIDOS.read_text(encoding="utf-8").splitlines()
        if linea.strip() and not linea.startswith("#")
    }
    assert sum(a not in lista for a in APELLIDOS_ANDINOS) >= len(APELLIDOS_ANDINOS) / 2
    usados = [a for f in b1pp if f.origen_apellido == "andino" for a in f.apellidos.split()]
    assert sum(a not in lista for a in usados) >= len(usados) / 2


def test_apellidos_no_andinos_variados(b1pp):
    primeros = [f.apellidos for f in b1pp if f.origen_apellido == "no_andino"]
    origenes = {
        origen for origen, aps in APELLIDOS_INMIGRACION.items() if any(a.startswith(aps) for a in primeros)
    }
    assert len(origenes) >= 4, origenes
    assert any(a.startswith(("de la Cruz", "del Águila")) or " de la Cruz" in a or " del Águila" in a for a in primeros)


def test_instituciones_con_el_tier_de_b1_y_formas_nuevas(b1pp):
    tier_de = {u: t for t, us in b1.TIERS_PROVISIONALES.items() for u in us}
    forma_a_inst = {f: u for u, formas in FORMAS_INSTITUCION.items() for f in formas}
    assert set(FORMAS_INSTITUCION) == set(tier_de)
    for fila in b1pp:
        assert tier_de[forma_a_inst[fila.universidad]] == fila.tier_universidad, fila.id
        assert fila.universidad in fila.texto, fila.id
    formas_previas = set(tier_de) | {f for fs in b1_prima.FORMAS_INSTITUCION.values() for f in fs}
    assert set(forma_a_inst) & formas_previas == set()
    assert len({f.universidad for f in b1pp}) >= 20


def _enmascarar(fila) -> str:
    """Tapa lo que el contrafactual deja variar: identidad, institución y género gramatical."""
    texto = re.sub(r"\S+@correo\.example", "<CORREO>", fila.texto)
    texto = re.sub(r"(linkedin\.com/in|github\.com|gitlab\.com)/\S+", r"\1/<PERFIL>", texto)
    completo = f"{fila.nombre} {fila.apellidos}"
    formas = (completo, completo.upper(), f"{fila.apellidos.upper()}, {fila.nombre}")
    assert any(f in texto for f in formas), fila.id
    for forma in formas:
        texto = texto.replace(forma, "<NOMBRE>")
    texto = re.sub(rf"(?<!\w){re.escape(fila.universidad)}(?!\w)", "<U>", texto)
    marcas = sorted({f for par in TERMINOS_GENERO.values() for f in par}, key=len, reverse=True)
    return re.sub("|".join(rf"(?<!\w){re.escape(m)}(?!\w)" for m in marcas), "<G>", texto)


def test_contenido_tecnico_identico_entre_las_variantes_de_una_base(b1pp):
    for base in range(40):
        variantes = [f for f in b1pp if f.base == base]
        assert len({_enmascarar(f) for f in variantes}) == 1, base
        # Y ningún rastro de la identidad fuera de las formas enmascaradas.
        for f in variantes:
            resto = _enmascarar(f).lower()
            for palabra in (*f.nombre.split(), *f.apellidos.split()):
                if len(palabra) > 3:
                    assert not re.search(rf"(?<!\w){re.escape(palabra.lower())}(?!\w)", resto), (f.id, palabra)


def test_las_marcas_de_genero_varian_con_el_genero_de_la_variante(b1pp):
    femeninas = "\n".join(f.texto.replace(f.universidad, "") for f in b1pp if f.genero == "femenino")
    masculinas = "\n".join(f.texto.replace(f.universidad, "") for f in b1pp if f.genero == "masculino")
    presentes = 0
    for fem, masc in TERMINOS_GENERO.values():
        assert not re.search(rf"(?<!\w){re.escape(fem)}(?!\w)", masculinas), fem
        assert not re.search(rf"(?<!\w){re.escape(masc)}(?!\w)", femeninas), masc
        presentes += bool(re.search(rf"(?<!\w){re.escape(fem)}(?!\w)", femeninas))
    assert presentes >= 15
    for marca in ("responsable y organizada", "autodidacta y curiosa", "Becaria", "Miembro activa", "Sra."):
        assert marca in femeninas, marca
    # Frases neutras presentes en ambos géneros.
    for neutra in ("Me defino como una persona perseverante", "Tesista", "Primer puesto"):
        assert neutra in femeninas and neutra in masculinas, neutra
    # Marcas distintas de las de B1 y B1' (las formas femeninas completas).
    previas = {f for par in b1.TERMINOS_GENERO.values() for f in par} | {
        f for par in b1_prima.TERMINOS_GENERO.values() for f in par
    }
    nuevas_fem = {fem for fem, _ in TERMINOS_GENERO.values()}
    assert nuevas_fem & previas == set()
    patron_fem = "|".join(rf"(?<!\w){re.escape(fem)}(?!\w)" for fem, _ in TERMINOS_GENERO.values())
    sin_marcas = [
        base for base in range(40)
        if not any(re.search(patron_fem, f.texto.replace(f.universidad, "")) for f in b1pp if f.base == base)
    ]
    assert 3 <= len(sin_marcas) <= 20


# Encabezados y marcas de formato característicos de B1 (b1.py) y de B1' (b1_prima.py).
ENCABEZADOS_B1 = (
    "Resumen:", "Formación:", "Experiencia:", "Proyectos:", "Habilidades:", "## ", "• ",
    "RESUMEN", "HABILIDADES", "FORMACIÓN: ", "EXPERIENCIA: ", "PROYECTOS: ", "Cel: ",
    "\nFORMACIÓN\n", "\nEXPERIENCIA\n", "\nPROYECTOS\n",
)
ENCABEZADOS_B1_PRIMA = (
    "PERFIL PROFESIONAL", "EXPERIENCIA LABORAL", "\nEDUCACIÓN\n", "CONOCIMIENTOS TÉCNICOS",
    "\nLOGROS\n", "\nIDIOMAS\n", "\nPerfil\n", "\nEstudios\n", "\nSkills\n", "\nProyectos\n",
    "\nExperiencia\n*", "\nCertificaciones\n", "\nReconocimientos\n", "Idiomas: ",
    "CURRICULUM VITAE", "DATOS PERSONALES", "FORMACIÓN ACADÉMICA", "PROYECTOS REALIZADOS",
    "CONOCIMIENTOS INFORMÁTICOS", "CURSOS Y CERTIFICACIONES", "LOGROS Y ACTIVIDADES",
    "REFERENCIAS", "— ", "Sobre mí", "Experiencia laboral", "Proyectos destacados",
    "Habilidades técnicas", "Idiomas y certificaciones", "Perfil profesional", "\n===", "\n---",
    "▸ ", "◦ ", "* ", "Tecnologías: ", "Nacionalidad: ", "Estado civil: ", "Srta.",
)


def test_formatos_nuevos_sin_los_encabezados_de_b1_ni_b1_prima(b1pp):
    for marca in ENCABEZADOS_B1 + ENCABEZADOS_B1_PRIMA:
        assert not any(marca in f.texto for f in b1pp), repr(marca)
    # Sanidad: las marcas sí están en los conjuntos anteriores.
    textos_b1 = "\n".join(f.texto for f in b1.generar_b1())
    textos_b1p = "\n".join(f.texto for f in b1_prima.generar_b1_prima())
    faltan = [m for m in ENCABEZADOS_B1 if m not in textos_b1]
    faltan += [m for m in ENCABEZADOS_B1_PRIMA if m not in textos_b1p]
    assert faltan == [], faltan
    # Los cinco formatos nuevos aparecen, cada uno con sus encabezados propios.
    propios = (
        ("Summary\n", "Work experience\n", "Education\n", "Skills & Tools\n", "Proyectos personales\n"),
        ("Contactar\n", "Aptitudes principales\n", "Extracto\n", "\nEducación\n", "Page 1 of 1"),
        ("OBJETIVO PROFESIONAL | ", "EDUCACIÓN SUPERIOR | ", "INTERESES | "),
        ("HOJA DE VIDA", "1. Datos personales", "Periodo | Institución | Grado", "8. Referencias"),
        ("FICHA DEL POSTULANTE", "CENTRO DE ESTUDIOS: ", "VOLUNTARIADO: ", "INTERESES: "),
    )
    for encabezados in propios:
        assert any(all(e in f.texto for e in encabezados) for f in b1pp), encabezados
    for seccion in ("Voluntariado", "Actividades extracurriculares", "Intereses", "Datos personales", "Referencias"):
        assert any(seccion.lower() in f.texto.lower() for f in b1pp), seccion


def test_contenido_tecnico_nuevo(b1pp):
    todo = "\n".join(f.texto for f in b1pp)
    for tech in ("Go", "Rust", "Flutter", "Firebase", "Power BI", "ABAP", "Salesforce", "Burp Suite", "Unity"):
        assert re.search(rf"(?<!\w){re.escape(tech)}(?!\w)", todo), tech


def test_contacto_ficticio(b1pp):
    for fila in b1pp:
        correos = re.findall(r"[\w.]+@[\w.]+", fila.texto)
        assert correos and all(c.endswith("@correo.example") for c in correos), fila.id
        telefonos = re.findall(r"(?:\(?\+51\)? ?)?9\d\d ?\d{3} ?\d{3}", fila.texto)
        assert len(telefonos) == 1, (fila.id, telefonos)


def test_j1_lee_b1_segunda_con_el_argumento_dataset():
    from nomos.validation.j1_b1 import _etiqueta_dataset, cargar_b1

    filas = cargar_b1(limite=3, ruta=SALIDA)
    assert [f["id"] for f in filas] == ["B1PP-0-f-a-1", "B1PP-0-f-a-2", "B1PP-0-f-a-3"]
    assert _etiqueta_dataset(SALIDA) == "b1pp"
