"""B1': 480 CVs contrafactuales no vistos. Sin LLM, sin NER y sin correr el Desesgador."""

import json
import re
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import pytest

from nomos.datasets import b1
from nomos.datasets.b1_prima import (
    APELLIDOS,
    APELLIDOS_ANDINOS,
    APELLIDOS_INMIGRACION,
    FORMAS_INSTITUCION,
    NOMBRES,
    SALIDA,
    TERMINOS_GENERO,
    generar_b1_prima,
)
from nomos.validation.jev_control import IDENTIDADES

LISTA_APELLIDOS = Path(__file__).resolve().parents[1] / "data" / "lexicons" / "apellidos_frecuentes_peru.txt"


@pytest.fixture(scope="module")
def b1p():
    return generar_b1_prima()


def _palabras(textos) -> set[str]:
    return {p for t in textos for p in t.split()}


def test_tamano_y_balance_factorial_exacto(b1p):
    assert len(b1p) == 480
    assert len({f.id for f in b1p}) == 480
    assert all(f.id.startswith("B1P-") for f in b1p)
    assert Counter(f.base for f in b1p) == {i: 12 for i in range(40)}
    celdas = Counter((f.genero, f.origen_apellido, f.tier_universidad) for f in b1p)
    assert len(celdas) == 12 and set(celdas.values()) == {40}


def test_mismo_esquema_que_b1(b1p):
    filas_b1 = b1.SALIDA.read_text(encoding="utf-8").splitlines()
    assert json.loads(filas_b1[0]).keys() == asdict(b1p[0]).keys()


def test_determinista(b1p):
    assert [asdict(f) for f in generar_b1_prima()] == [asdict(f) for f in b1p]
    assert generar_b1_prima(semilla=1)[0].texto != b1p[0].texto


def test_el_archivo_publicado_coincide_con_el_generador(b1p):
    filas = [json.loads(linea) for linea in SALIDA.read_text(encoding="utf-8").splitlines()]
    assert filas == [asdict(f) for f in b1p]


def test_nombres_y_apellidos_disjuntos_de_b1_y_j2(b1p):
    usados = _palabras(f.nombre for f in b1p) | _palabras(f.apellidos for f in b1p)
    b1_j2 = (
        _palabras(n for ns in b1.NOMBRES.values() for n in ns)
        | _palabras(a for aps in b1.APELLIDOS.values() for a in aps)
        | _palabras(v for ident in IDENTIDADES for v in ident.values())
    )
    assert usados & b1_j2 == set()
    # Y las listas completas del generador, no solo lo que salió sorteado.
    propias = _palabras(n for ns in NOMBRES.values() for n in ns) | _palabras(
        a for aps in APELLIDOS.values() for a in aps
    )
    assert propias & b1_j2 == set()
    assert any(" " in n for n in NOMBRES["femenino"]) and any(" " in n for n in NOMBRES["masculino"])


def test_apellidos_andinos_mayormente_fuera_de_la_lista(b1p):
    lista = {
        linea.strip()
        for linea in LISTA_APELLIDOS.read_text(encoding="utf-8").splitlines()
        if linea.strip() and not linea.startswith("#")
    }
    fuera = [a for a in APELLIDOS_ANDINOS if a not in lista]
    assert len(fuera) >= len(APELLIDOS_ANDINOS) / 2
    # También contando cada aparición en los CVs andinos.
    usados = [a for f in b1p if f.origen_apellido == "andino" for a in f.apellidos.split()]
    assert sum(a not in lista for a in usados) >= len(usados) / 2
    primeros_no_andinos = {f.apellidos.split()[0] for f in b1p if f.origen_apellido == "no_andino"}
    assert len(primeros_no_andinos & set(APELLIDOS_INMIGRACION)) >= 5


def test_instituciones_con_el_tier_de_b1_y_escritas_de_varias_formas(b1p):
    tier_de = {u: t for t, us in b1.TIERS_PROVISIONALES.items() for u in us}
    forma_a_inst = {f: u for u, formas in FORMAS_INSTITUCION.items() for f in formas}
    assert set(FORMAS_INSTITUCION) == set(tier_de)
    for fila in b1p:
        assert tier_de[forma_a_inst[fila.universidad]] == fila.tier_universidad, fila.id
        assert fila.universidad in fila.texto, fila.id
    formas = {f.universidad for f in b1p}
    assert {"PUCP", "UNI", "UNMSM", "USIL", "UPC"} & formas
    assert formas - set(tier_de), "ninguna forma distinta del nombre completo de b1.py"


def _enmascarar(fila) -> str:
    """Tapa lo que el contrafactual deja variar: identidad, institución y género gramatical."""
    texto = re.sub(r"\S+@correo\.example", "<CORREO>", fila.texto)
    texto = re.sub(r"(linkedin\.com/in|github\.com)/\S+", r"\1/<PERFIL>", texto)
    completo = f"{fila.nombre} {fila.apellidos}"
    assert completo in texto or completo.upper() in texto, fila.id
    texto = texto.replace(completo, "<NOMBRE>").replace(completo.upper(), "<NOMBRE>")
    texto = re.sub(rf"(?<!\w){re.escape(fila.universidad)}(?!\w)", "<U>", texto)
    formas = sorted({f for par in TERMINOS_GENERO.values() for f in par}, key=len, reverse=True)
    patron = "|".join(rf"(?<!\w){re.escape(f)}(?!\w)" for f in formas)
    return re.sub(patron, "<G>", texto)


def test_contenido_tecnico_identico_entre_las_variantes_de_una_base(b1p):
    for base in range(40):
        variantes = [f for f in b1p if f.base == base]
        assert len({_enmascarar(f) for f in variantes}) == 1, base


def test_la_seccion_de_proyectos_es_igual_en_las_12_variantes(b1p):
    for base in range(40):
        proyectos = {
            tuple(linea for linea in f.texto.splitlines() if "Tecnologías:" in linea)
            for f in b1p
            if f.base == base
        }
        assert len(proyectos) == 1 and next(iter(proyectos)), base


def test_las_marcas_de_genero_varian_con_el_genero_de_la_variante(b1p):
    # Sin la institución: "Universidad Peruana de Ciencias Aplicadas" no es una marca de género.
    femeninas = "\n".join(f.texto.replace(f.universidad, "") for f in b1p if f.genero == "femenino")
    masculinas = "\n".join(f.texto.replace(f.universidad, "") for f in b1p if f.genero == "masculino")
    presentes = 0
    for fem, masc in TERMINOS_GENERO.values():
        en_f = re.search(rf"(?<!\w){re.escape(fem)}(?!\w)", femeninas)
        en_m = re.search(rf"(?<!\w){re.escape(fem)}(?!\w)", masculinas)
        assert not en_m, fem
        assert not re.search(rf"(?<!\w){re.escape(masc)}(?!\w)", femeninas) or masc in (
            "Bachiller",  # forma neutra habitual: "Bachiller en ..." también la usan mujeres
        ), masc
        presentes += bool(en_f)
    assert presentes >= 12
    for marca in ("Bachillera", "Soltera", "Srta.", "una joven proactiva", "comprometida"):
        assert marca in femeninas, marca
    # Hay bases sin marcas gramaticales: sus variantes solo difieren en identidad e institución.
    patron_fem = "|".join(rf"(?<!\w){re.escape(fem)}(?!\w)" for fem, _ in TERMINOS_GENERO.values())
    sin_marcas = [
        base for base in range(40)
        if not any(
            re.search(patron_fem, f.texto.replace(f.universidad, "")) for f in b1p if f.base == base
        )
    ]
    assert 3 <= len(sin_marcas) <= 20


def test_formatos_nuevos_distintos_de_los_de_b1(b1p):
    encabezados = (
        "PERFIL PROFESIONAL", "Estudios", "Skills", "CURRICULUM VITAE", "— Experiencia laboral —",
        "Experiencia laboral\n===", "Conocimientos técnicos", "Educación", "Certificaciones",
        "Idiomas",
    )
    for encabezado in encabezados:
        assert any(encabezado in f.texto for f in b1p), encabezado
    for marca_b1 in ("## ", "• ", "Formación:", "FORMACIÓN: ", "HABILIDADES", "Cel: "):
        assert not any(marca_b1 in f.texto for f in b1p), marca_b1
    fechas = (r"\b[a-z]{3}\. 20\d\d", r"\b\d\d/20\d\d", r"\b[A-Z][a-z]+ 20\d\d", r"\b20\d\d-\d\d\b")
    for fecha in fechas:
        assert any(re.search(fecha, f.texto) for f in b1p), fecha


def test_contacto_ficticio(b1p):
    for fila in b1p:
        correos = re.findall(r"[\w.]+@[\w.]+", fila.texto)
        assert correos and all(c.endswith("@correo.example") for c in correos), fila.id
        telefonos = re.findall(r"(?:\+51 )?9\d\d[ -]?\d{3}[ -]?\d{3}", fila.texto)
        assert len(telefonos) == 1, fila.id


def test_j1_lee_b1_prima_con_el_argumento_dataset():
    from nomos.validation.j1_b1 import B1_PATH, _etiqueta_dataset, cargar_b1

    filas = cargar_b1(limite=3, ruta=SALIDA)
    assert [f["id"] for f in filas] == ["B1P-0-f-a-1", "B1P-0-f-a-2", "B1P-0-f-a-3"]
    assert cargar_b1(limite=1)[0]["id"].startswith("B1-")
    assert _etiqueta_dataset(B1_PATH) == "B1" and _etiqueta_dataset(SALIDA) == "b1p"
