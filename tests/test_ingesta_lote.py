"""P1.4 ampliado: flujo local de 3 pasos para CV en cualquier formato (normalizar a Markdown,
marcar identidad para revisión humana, perfil neutro del .md revisado) y su purga.
Todos los CV son sintéticos; sin NER (`--sin-ner`) para no cargar spaCy en la suite."""

import io
import json
import time
import zipfile
from datetime import date

import cv_sinteticos
import docx
import pytest

from nomos import ingesta, purga
from nomos.api.cv_archivo import CVIlegible, TipoNoAdmitido, texto_de_archivo
from nomos.debias.determinista import a_markdown, perfil_determinista, secciones

IZQUIERDA = """Experiencia
Empresa ficticia de reparto
enero 2023 - junio 2023
Desarrollé APIs con FastAPI y PostgreSQL.

Formación
Bachiller en Ingeniería de Sistemas, universidad ficticia"""
DERECHA = """Habilidades
Python, Docker, Git

Idiomas
Inglés intermedio"""


def _png() -> bytes:
    return cv_sinteticos.png()


def _pdf_dos_columnas(con_foto: bool = True) -> bytes:
    # La columna derecha va primero en el archivo: el orden del archivo no es el de lectura.
    return cv_sinteticos.pdf(
        [(40, 800, "Rosa Ficticia Quispe · rosa.ficticia@correo.example")]
        + cv_sinteticos.columna(330, 760, DERECHA) + cv_sinteticos.columna(40, 760, IZQUIERDA),
        foto=con_foto,
    )


def _docx_con_tablas_y_foto() -> bytes:
    d = docx.Document()
    d.add_picture(io.BytesIO(_png()))
    d.add_paragraph("Rosa Ficticia Quispe")
    d.add_paragraph("EXPERIENCIA PROFESIONAL")
    t = d.add_table(rows=1, cols=3)
    t.cell(0, 0).text, t.cell(0, 1).text, t.cell(0, 2).text = "03.2024 – 08.2024", "Empresa ficticia", "Java"
    d.add_paragraph("Conocimientos")
    t = d.add_table(rows=2, cols=2)
    t.cell(0, 0).text, t.cell(0, 1).text = "Spring Boot", "Avanzado"
    t.cell(1, 0).text, t.cell(1, 1).text = "MySQL", "Básico"
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


# --- Paso 1: normalizar -----------------------------------------------------------------------


def test_pdf_a_dos_columnas_respeta_el_orden_de_lectura():
    texto = texto_de_archivo(_pdf_dos_columnas())
    # Toda la columna izquierda antes que la derecha, y el nombre (a todo lo ancho) primero.
    assert texto.index("Rosa") < texto.index("Experiencia") < texto.index("Formación") < texto.index("Habilidades")
    assert texto.index("Habilidades") < texto.index("Idiomas")


def test_la_foto_se_descarta():
    con, sin = texto_de_archivo(_pdf_dos_columnas(True)), texto_de_archivo(_pdf_dos_columnas(False))
    assert con == sin and "image" not in con.lower()


def test_markdown_con_secciones_normalizadas():
    md = a_markdown(texto_de_archivo(_pdf_dos_columnas()))
    titulos = [linea for linea in md.splitlines() if linea.startswith("# ")]
    assert titulos == ["# Experiencia", "# Formación", "# Habilidades", "# Otros"]
    otros = md.split("# Otros", 1)[1]
    assert "Rosa" in otros and "Idiomas" in otros  # nada se pierde: lo no clasificado va a Otros


def test_docx_con_tablas_y_foto_se_normaliza():
    md = a_markdown(texto_de_archivo(_docx_con_tablas_y_foto()))
    assert "03.2024 – 08.2024 | Empresa ficticia | Java" in md.split("# Experiencia", 1)[1]
    assert "Spring Boot | Avanzado" in md.split("# Habilidades", 1)[1]


# --- Pasos 2 y 3: marcar y perfil del revisado ------------------------------------------------


def test_marcar_senala_la_identidad_y_desmarcar_la_tapa():
    texto = texto_de_archivo(_pdf_dos_columnas())
    md = a_markdown(texto)
    marcado, marcas = ingesta.marcar(md, texto, use_ner=False)
    assert "[[CORREO|rosa.ficticia@correo.example]]" in marcado
    assert "[[CANDIDATO|Rosa Ficticia Quispe]]" in marcado
    assert marcas["CORREO"] == 1 and marcas["CANDIDATO"] >= 1
    limpio = ingesta.desmarcar(marcado)
    assert "Rosa" not in limpio and "[CORREO]" in limpio


def test_una_marca_agregada_por_la_persona_revisora_se_respeta():
    md = "# Experiencia\nPracticante en Ficticia SAC, enero 2024 - junio 2024 (Python)\n"
    revisado = md.replace("Ficticia SAC", "[[EMPRESA|Ficticia SAC]]")
    perfil = ingesta.perfil_revisado(revisado, use_ner=False)
    assert "Python" in perfil.technologies and perfil.experience_months == 6
    assert "Ficticia" not in ingesta.desmarcar(revisado)


# --- Comando en lote y purga ------------------------------------------------------------------


@pytest.fixture
def carpetas(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NOMOS_PRUEBAS", "1")  # --sin-ner solo en pruebas (F3-ANO-16)
    entrada = tmp_path / "data" / "private" / "cv"  # los originales también son privados (F3-ANO-18)
    entrada.mkdir(parents=True)
    (entrada / "rosa.pdf").write_bytes(_pdf_dos_columnas())
    (entrada / "rosa.docx").write_bytes(_docx_con_tablas_y_foto())
    (entrada / "vacio.txt").write_text("Rosa Ficticia\nMe gusta el ajedrez.", encoding="utf-8")
    (entrada / "foto.png").write_bytes(_png())
    return entrada, tmp_path / "data" / "private" / "ingesta"


def test_lote_resume_sin_datos_en_claro(carpetas, capsys):
    entrada, salida = carpetas
    assert ingesta.main(["marcar", "--entrada", str(entrada), "--salida", str(salida), "--sin-ner"]) == 0
    consola = capsys.readouterr().out
    assert "Rosa" not in consola and "rosa" not in consola and "correo.example" not in consola
    assert consola.count("perfil vacío: no") == 2 and consola.count("perfil vacío: sí") == 1
    assert "error" in consola  # la imagen suelta no es un CV
    assert len(list(salida.glob("*.marcado.md"))) == 3 and len(list(salida.glob("*.normalizado.md"))) == 3

    assert ingesta.main(["perfil", "--salida", str(salida), "--sin-ner"]) == 0
    perfiles = [json.loads(p.read_text(encoding="utf-8")) for p in salida.glob("*.perfil.json")]
    assert len(perfiles) == 3 and sum(not (p["technologies"] or p["skills"]) for p in perfiles) == 1
    assert "Rosa" not in capsys.readouterr().out


def test_la_salida_debe_estar_en_data_private(carpetas, tmp_path):
    entrada, _ = carpetas
    with pytest.raises(SystemExit):
        ingesta.main(["marcar", "--entrada", str(entrada), "--salida", str(tmp_path / "fuera")])


def test_la_purga_borra_los_md_con_acta(carpetas, tmp_path):
    entrada, salida = carpetas
    ingesta.main(["marcar", "--entrada", str(entrada), "--salida", str(salida), "--sin-ner"])
    acta = tmp_path / "data" / "private" / "actas" / "acta.json"
    assert purga.main(["--ingesta", str(salida), "--acta", str(acta)]) == 0
    assert not salida.exists()
    datos = json.loads(acta.read_text(encoding="utf-8"))
    assert datos["verificado"] and len(datos["borrado"]) >= 7  # 3 + 3 .md y el índice
    assert "Rosa" not in acta.read_text(encoding="utf-8")


# --- Vuelta 1 del revisor -----------------------------------------------------------------------


def test_harvard_con_fechas_a_la_derecha_no_separa_cada_fecha_de_su_empleo():
    datos = cv_sinteticos.pdf([
        (40, 800, "Experiencia"),
        (40, 780, "Empresa Uno"), (450, 780, "2021 - 2022"),
        (40, 766, "Desarrollé servicios en Python para el área de ventas y compras de la empresa."),
        (40, 740, "Empresa Dos"), (450, 740, "2023 - 2024"),
        (40, 726, "Mantuve una API en Java para el registro de pedidos de clientes en línea."),
    ])
    texto = texto_de_archivo(datos)
    assert texto.index("Empresa Uno") < texto.index("2021 - 2022") < texto.index("Empresa Dos")


def test_pdf_que_se_infla_se_corta_rapido():
    inicio = time.monotonic()
    with pytest.raises(CVIlegible):
        texto_de_archivo(cv_sinteticos.pdf_que_se_infla(40))
    assert time.monotonic() - inicio < 20


def test_extraccion_que_tarda_se_corta_por_tiempo():
    with pytest.raises(CVIlegible, match="tard"):
        texto_de_archivo(_pdf_dos_columnas(), tiempo=0.001)


def test_docm_con_macros_se_rechaza():
    buf = io.BytesIO()
    docx.Document().save(buf)
    with zipfile.ZipFile(io.BytesIO(buf.getvalue())) as z, zipfile.ZipFile(salida := io.BytesIO(), "w") as w:
        for item in z.infolist():
            w.writestr(item, z.read(item))
        w.writestr("word/vbaProject.bin", b"macro")
    with pytest.raises(TipoNoAdmitido):
        texto_de_archivo(salida.getvalue())


@pytest.mark.parametrize("carpeta", ["data/private", "data/private/."])
def test_la_purga_no_acepta_data_private_entera(carpetas, tmp_path, carpeta):
    entrada, salida = carpetas
    ingesta.main(["marcar", "--entrada", str(entrada), "--salida", str(salida), "--sin-ner"])
    privado = tmp_path / "data" / "private"
    (privado / "nomos_secreto.key").write_bytes(b"k" * 32)
    with pytest.raises(SystemExit):
        purga.main(["--ingesta", carpeta])
    assert (privado / "nomos_secreto.key").exists() and salida.exists()


def test_la_purga_exige_el_indice_y_solo_borra_lo_de_la_ingesta(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    otra = tmp_path / "data" / "private" / "otra"
    otra.mkdir(parents=True)
    (otra / "notas.txt").write_text("x", encoding="utf-8")
    with pytest.raises(SystemExit):  # sin indice.json no es una carpeta de la ingesta
        purga.main(["--ingesta", str(otra)])
    (otra / "indice.json").write_text("{}", encoding="utf-8")
    (otra / "cv-1.marcado.md").write_text("x", encoding="utf-8")
    assert purga.main(["--ingesta", str(otra), "--acta", str(tmp_path / "data/private/a.json")]) == 0
    assert (otra / "notas.txt").exists() and not (otra / "cv-1.marcado.md").exists()


def test_la_ingesta_no_escribe_en_data_private_entera(carpetas):
    entrada, _ = carpetas
    with pytest.raises(SystemExit):
        ingesta.main(["marcar", "--entrada", str(entrada), "--salida", "data/private", "--sin-ner"])


# --- Vuelta 2 del revisor -----------------------------------------------------------------------


@pytest.mark.parametrize("x_derecha", [330, 400, 430, 460, 480])
def test_barra_lateral_derecha_corta_no_se_intercala(x_derecha):
    izq = "EXPERIENCIA\nEmpresa Uno, practicante\nenero 2023 - junio 2023\nFORMACION\nUniversidad Ficticia"
    der = "HABILIDADES\nPython\nDocker\nIDIOMAS\nIngles"
    texto = texto_de_archivo(cv_sinteticos.pdf(
        [(40, 800, "Ana Ficticia")] + cv_sinteticos.columna(40, 770, izq)
        + cv_sinteticos.columna(x_derecha, 770, der)))
    lineas = texto.splitlines()
    assert lineas.index("Universidad Ficticia") < lineas.index("HABILIDADES")


def test_barra_derecha_con_texto_largo_a_la_izquierda():
    izq = ("Perfil\nDesarrolladora backend con experiencia construyendo servicios web y datos\n"
           "Experiencia\nEmpresa ficticia de reparto, practicante\nmarzo de 2023 - febrero de 2024\n"
           "Formacion\nUniversidad Ficticia, Ingenieria de Sistemas, 2018 - 2022")
    der = "Habilidades\nPython\nGit\nDocker\nIdiomas\nIngles avanzado"
    texto = texto_de_archivo(cv_sinteticos.pdf(
        [(40, 810, "Rosa Ficticia")] + cv_sinteticos.columna(40, 780, izq)
        + cv_sinteticos.columna(420, 780, der)))
    perfil = perfil_determinista(texto, hoy=date(2026, 11, 19))
    assert perfil.experience_months == 12 and {"Python", "Git", "Docker"} <= set(perfil.technologies)


def test_tabla_de_niveles_a_la_derecha_no_es_otra_columna():
    datos = cv_sinteticos.pdf(
        [(50, 800, "HABILIDADES")] + [(50, 785 - 14 * i, k) for i, k in enumerate(["Python", "Docker"])]
        + [(300, 785 - 14 * i, v) for i, v in enumerate(["Avanzado", "Intermedio"])])
    lineas = texto_de_archivo(datos).splitlines()
    assert lineas.index("Python") < lineas.index("Avanzado") < lineas.index("Docker")


def test_encabezados_centrados_no_parten_columnas():
    # Una columna (Harvard) con encabezados centrados y fechas a la derecha.
    datos = cv_sinteticos.pdf([
        (230, 800, "Ana Ficticia"), (250, 780, "EXPERIENCIA"),
        (50, 765, "Empresa Uno - Practicante"), (460, 765, "03/2023 - 08/2023"), (50, 751, "APIs con Python."),
        (50, 737, "Empresa Dos - Analista"), (460, 737, "01/2024 - 12/2024"), (50, 723, "Reportes con SQL."),
        (250, 700, "EDUCACION"), (50, 685, "Universidad Ficticia"), (460, 685, "2017 - 2022"),
        (250, 660, "HABILIDADES"), (50, 645, "Python, Docker, Git"),
    ])
    texto = texto_de_archivo(datos)
    s = secciones(texto)
    assert "Universidad Ficticia" in s.get("formacion", "") and "Docker" in s.get("habilidades", "")
    assert perfil_determinista(texto, hoy=date(2026, 11, 19)).experience_months == 18
