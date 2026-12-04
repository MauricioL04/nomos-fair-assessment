"""P1.4: CV reales en formatos diversos (PDF con texto, DOCX, texto pegado) y perfil determinista
que no sale vacío por no hallar encabezados exactos. Todos los CV son sintéticos."""

import base64
import io
import zipfile
from datetime import date

import docx
import pytest
from fastapi.testclient import TestClient

from nomos.api.cv_archivo import CVIlegible, TipoNoAdmitido, texto_de_archivo
from nomos.api.main import app
from nomos.api.sessions import InMemoryStore, Runtime, get_runtime, get_store
from nomos.debias.determinista import _meses_por_fechas, perfil_determinista, secciones
from nomos.debias.pipeline import perfil_vacio
from nomos.orchestrator.demo import FakeLLM

HOY = date(2026, 11, 19)  # `hoy` fijo: el perfil no depende del día en que corre la prueba


def _perfil(texto):
    return perfil_determinista(texto, hoy=HOY)


# --- Fixtures sintéticos: tres estructuras distintas ------------------------------------------

# 1) Estilo LinkedIn exportado a PDF: encabezados en inglés/español sin dos puntos.
CV_LINKEDIN = """Contactar
999 000 111 (Mobile)
persona.ficticia@correo.example
Aptitudes principales
Python
Django
Experiencia
Empresa ficticia de reparto
Practicante backend
marzo de 2024 - agosto de 2024 (6 meses)
Construí servicios REST con Django y PostgreSQL.
Educación
Universidad Ficticia del Sur
Bachiller en Ingeniería de Software · (2019 - 2023)"""

# 2) Hoja de vida numerada con tablas y fechas en rangos, sin «N meses».
CV_NUMERADO = """HOJA DE VIDA
1. Datos personales
Correo : persona@correo.example
2. Grados y estudios
2018-I – 2023-II | Universidad Ficticia | Bachiller en Ingeniería de Sistemas
3. Experiencia preprofesional y profesional
06.2024 – 04.2025 | Empresa ficticia | Desarrolladora backend
Funciones: microservicios en Go con Gin y Docker.
4. Proyectos de curso y personales
Acortador de URLs | Rutas y caché | PostgreSQL, Redis
5. Herramientas informáticas
Herramienta | Nivel
Kubernetes | Básico
Git | Avanzado"""

# 3) Texto pegado sin ningún encabezado.
CV_SIN_ENCABEZADOS = """Persona Ficticia, Lima.
Egresada de Ingeniería de Sistemas en una universidad ficticia.
Trabajé en una empresa ficticia de enero 2023 a diciembre 2023 haciendo una API REST con
FastAPI y PostgreSQL; usé pytest y Docker a diario."""

# Negativo: nada técnico en ningún lado.
CV_SIN_TECNICO = """Persona Ficticia
Correo: persona@correo.example
Me gusta leer, el ajedrez y el ciclismo. Soy puntual y responsable.
Idiomas: español nativo."""


# --- Encabezados con variantes reales ---------------------------------------------------------


@pytest.mark.parametrize("encabezado, seccion", [
    ("Skills", "habilidades"), ("SKILLS & TOOLS", "habilidades"), ("Technical Skills", "habilidades"),
    ("Habilidades técnicas", "habilidades"), ("HABILIDADES TÉCNICAS:", "habilidades"),
    ("Conocimientos", "habilidades"), ("Aptitudes principales", "habilidades"),
    ("5. Herramientas informáticas", "habilidades"), ("Lenguajes de programación", "habilidades"),
    ("Experiencia laboral", "experiencia"), ("EXPERIENCIA PROFESIONAL", "experiencia"),
    ("Work Experience", "experiencia"), ("3. Experiencia preprofesional y profesional", "experiencia"),
    ("Educación", "formacion"), ("Formación académica", "formacion"), ("EDUCATION", "formacion"),
    ("2. Grados y estudios", "formacion"),
    ("Proyectos personales", "proyectos"), ("Personal Projects", "proyectos"),
    ("4. Proyectos de curso y personales", "proyectos"),
])
def test_reconoce_variantes_de_encabezado(encabezado, seccion):
    s = secciones(f"{encabezado}\nPython, Docker\nOtra línea")
    assert "Python" in s.get(seccion, "")


def test_encabezado_con_barra_en_la_misma_linea():
    s = secciones("HERRAMIENTAS | JavaScript, Git\nEXPERIENCIA PREPROFESIONAL | Aún sin prácticas")
    assert "JavaScript" in s["habilidades"]
    assert "experiencia" in s


def test_encabezado_desconocido_subrayado_cierra_la_seccion():
    s = secciones("Conocimientos técnicos\n=====\nPython\n\nLogros\n======\nTercio superior")
    assert "Tercio" not in s["habilidades"]


def test_los_rotulos_internos_no_son_habilidades():
    perfil = _perfil("Conocimientos\nLenguajes: SQL, Python\nBlandas: Trabajo en equipo")
    assert perfil.skills == ["Trabajo en equipo"] and {"SQL", "Python"} <= set(perfil.technologies)


def test_una_frase_que_empieza_con_la_palabra_clave_no_es_encabezado():
    s = secciones("Habilidades:\nPython\nExperiencia en ventas de seguros durante dos años.")
    assert "ventas" in s["habilidades"] and "experiencia" not in s


# --- Respaldo sin encabezados y meses por rangos de fechas ------------------------------------


def test_sin_encabezados_detecta_tecnologias_en_todo_el_texto():
    perfil = _perfil(CV_SIN_ENCABEZADOS)
    assert {"FastAPI", "PostgreSQL", "pytest", "Docker"} <= set(perfil.technologies)
    assert perfil.experience_months == 12
    assert not perfil_vacio(perfil)


@pytest.mark.parametrize("texto, meses", [
    ("06.2024 – 04.2025 | Empresa", 11),
    ("marzo de 2024 - agosto de 2024", 6),
    ("Jan 2022 - Dec 2022", 12),
    ("01/2023 - 06/2023 y 04/2023 - 09/2023", 9),  # solapados: no se cuentan dos veces
    ("enero 2025 - actualidad", 5),  # hasta `hoy` = mayo 2025
    ("2021 - 2022", 24),  # solo años: de enero del primero a diciembre del segundo
])
def test_meses_por_rangos_de_fechas(texto, meses):
    assert _meses_por_fechas(texto, hoy=date(2025, 5, 20)) == meses


@pytest.mark.parametrize("cv", [CV_LINKEDIN, CV_NUMERADO, CV_SIN_ENCABEZADOS])
def test_ninguna_estructura_deja_el_perfil_vacio(cv):
    assert not perfil_vacio(_perfil(cv))


def test_cv_numerado_no_pierde_secciones():
    s = secciones(CV_NUMERADO)
    assert {"formacion", "experiencia", "proyectos", "habilidades"} <= set(s)
    perfil = _perfil(CV_NUMERADO)
    assert {"Go", "Docker", "PostgreSQL", "Redis", "Kubernetes", "Git"} <= set(perfil.technologies)
    assert perfil.experience_months == 11  # de la experiencia, no de los estudios 2018–2023


def test_una_fila_de_fechas_en_mayusculas_no_es_encabezado():
    # "2018-I – 2023-II".isupper() es True: no debe cerrar la sección de formación.
    assert "Universidad Ficticia" in secciones(CV_NUMERADO)["formacion"]


def test_cv_sin_nada_tecnico_sigue_vacio():
    assert perfil_vacio(_perfil(CV_SIN_TECNICO))


# --- Extracción de archivos (en memoria) ------------------------------------------------------


def _pdf(lineas: list[str]) -> bytes:
    """PDF mínimo de una página con Helvetica; `lineas=[]` simula un escaneado (sin texto)."""
    def esc(t: str) -> bytes:
        return t.encode("cp1252").replace(b"\\", b"\\\\").replace(b"(", b"\\(").replace(b")", b"\\)")
    flujo = b"BT /F1 11 Tf 14 TL 50 800 Td " + b" ".join(b"(" + esc(x) + b") '" for x in lineas) + b" ET"
    objetos = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents 4 0 R "
         b"/Resources << /Font << /F1 5 0 R >> >> >>"),
        b"<< /Length %d >>\nstream\n" % len(flujo) + flujo + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    ]
    out, offsets = bytearray(b"%PDF-1.4\n"), []
    for i, obj in enumerate(objetos, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + obj + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objetos) + 1)
    out += b"".join(b"%010d 00000 n \n" % o for o in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objetos) + 1, xref)
    return bytes(out)


def _docx_con_tabla() -> bytes:
    d = docx.Document()
    d.add_paragraph("Persona Ficticia")
    d.add_heading("Formación académica", level=2)
    d.add_paragraph("Bachiller en Ingeniería de Sistemas, universidad ficticia (2023).")
    d.add_heading("Conocimientos", level=2)
    tabla = d.add_table(rows=2, cols=2)
    tabla.cell(0, 0).text, tabla.cell(0, 1).text = "Python", "Avanzado"
    tabla.cell(1, 0).text, tabla.cell(1, 1).text = "Spring Boot", "Básico"
    d.add_heading("Proyectos personales", level=2)
    d.add_paragraph("API de reservas (Java, Spring Boot, MySQL)")
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


def test_pdf_con_texto_conserva_las_secciones():
    texto = texto_de_archivo(_pdf(CV_LINKEDIN.splitlines()))
    assert "Aptitudes principales" in texto and "Educación" in texto
    perfil = _perfil(texto)
    assert {"Python", "Django", "PostgreSQL"} <= set(perfil.technologies)
    assert perfil.experience_months == 6


def test_docx_lee_parrafos_y_tablas_en_orden():
    texto = texto_de_archivo(_docx_con_tabla())
    assert texto.index("Conocimientos") < texto.index("Spring Boot") < texto.index("Proyectos personales")
    perfil = _perfil(texto)
    assert {"Python", "Spring Boot", "Java", "MySQL"} <= set(perfil.technologies)
    assert len(perfil.projects) == 1


def test_pdf_escaneado_da_un_error_claro():
    with pytest.raises(CVIlegible, match="escaneado"):
        texto_de_archivo(_pdf([]))


@pytest.mark.parametrize("datos", [
    b"\x89PNG\r\n\x1a\n" + b"0" * 100,  # imagen
    b"MZ\x90\x00",  # ejecutable
    "Habilidades: Python".encode("utf-16"),  # no es UTF-8
])
def test_tipo_verificado_por_contenido(datos):
    with pytest.raises(TipoNoAdmitido):
        texto_de_archivo(datos)


def test_zip_que_no_es_docx_se_rechaza():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("hola.txt", "Python")
    with pytest.raises(TipoNoAdmitido):
        texto_de_archivo(buf.getvalue())


def test_docx_que_se_infla_al_descomprimir_se_rechaza():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", "<x/>")
        z.writestr("word/document.xml", "0" * 60_000_000)
    with pytest.raises(CVIlegible, match="grande"):
        texto_de_archivo(buf.getvalue())


def test_texto_plano_utf8_se_acepta():
    assert texto_de_archivo(b"Habilidades: Python") == "Habilidades: Python"


# --- API: POST /sesiones con archivo ----------------------------------------------------------


@pytest.fixture
def cliente(tmp_path):
    runtime = Runtime(
        llm=FakeLLM(), models={"anonymizer": "local:determinista", "assistant": "falso", "judge": "falso"},
        evaluator_key="clave", use_docker=False, use_ner=False, runs_dir=tmp_path, a1_local=True,
        secreto=b"clave-de-prueba-de-al-menos-32-bytes!!",
    )
    app.dependency_overrides[get_runtime] = lambda: runtime
    app.dependency_overrides[get_store] = lambda: InMemoryStore()
    yield TestClient(app)
    app.dependency_overrides.clear()


def _b64(datos: bytes) -> str:
    return base64.b64encode(datos).decode()


@pytest.mark.parametrize("cuerpo", [
    {"cv_archivo": _b64(_pdf(CV_LINKEDIN.splitlines()))},
    {"cv_archivo": _b64(_docx_con_tabla())},
    {"cv": CV_NUMERADO},
    {"cv": CV_SIN_ENCABEZADOS},
])
def test_api_acepta_los_tres_formatos_en_modo_real(cliente, cuerpo):
    assert cliente.post("/sesiones", json={"consentimiento": True, **cuerpo}).status_code == 201


def test_api_pdf_escaneado_responde_422_claro(cliente):
    r = cliente.post("/sesiones", json={"consentimiento": True, "cv_archivo": _b64(_pdf([]))})
    assert r.status_code == 422 and "escaneado" in r.json()["detail"]


def test_api_tipo_no_admitido_responde_415(cliente):
    r = cliente.post("/sesiones", json={"consentimiento": True, "cv_archivo": _b64(b"\x89PNG\r\n\x1a\n")})
    assert r.status_code == 415


@pytest.mark.parametrize("cuerpo", [
    {},  # ni texto ni archivo
    {"cv": "Python", "cv_archivo": _b64(b"Python")},  # los dos
    {"cv_archivo": "no es base64 !!"},
])
def test_api_exige_exactamente_un_cv_valido(cliente, cuerpo):
    assert cliente.post("/sesiones", json={"consentimiento": True, **cuerpo}).status_code == 422


def test_api_archivo_demasiado_grande(cliente):
    enorme = _b64(b"%PDF-" + b"0" * 6_000_000)
    assert cliente.post("/sesiones", json={"consentimiento": True, "cv_archivo": enorme}).status_code == 422


def test_api_cv_sin_nada_tecnico_responde_422(cliente):
    r = cliente.post("/sesiones", json={"consentimiento": True, "cv": CV_SIN_TECNICO})
    assert r.status_code == 422 and "perfil" in r.json()["detail"]


def test_api_rechaza_ambos_cv_sin_eco_del_cv_en_el_error(cliente):
    r = cliente.post("/sesiones", json={"consentimiento": True, "cv": "Ana DNI 12345678",
                                        "cv_archivo": "QQ=="})
    assert r.status_code == 422 and "12345678" not in r.text


# --- Vuelta 1 del revisor: meses inflados, términos ambiguos, edad -------------------------------


@pytest.mark.parametrize("texto", [
    "Formación\n- Ingeniería de Sistemas, UNI (2015 - 2020)\nHabilidades\nPython",
    "Formación: Ingeniería de Sistemas UNI 2015 - 2020\nHabilidades: Python",
    "Habilidades\nPython\nProyectos\n- App de notas (Flask) 2021 - 2023",
    "Voluntariado\nCruz Roja, 2016 - 2024\nHabilidades\nPython",
    "I.E. San Martín 2008 - 2014\nPython y Git",
    "Tengo 25 años. Sé Python.",
])
def test_fechas_de_estudios_proyectos_u_otros_no_son_experiencia(texto):
    assert _perfil(texto).experience_months == 0


def test_la_edad_en_experiencia_no_cuenta():
    assert _perfil("Experiencia\nTengo 25 años y busco mi primera práctica con Python.").experience_months == 0
    assert _perfil("Experiencia\nDesarrollador Python durante 2 años.").experience_months == 24


@pytest.mark.parametrize("texto", [
    "Ruby Mamani\nMe gusta leer. Soy puntual y responsable.",
    "Persona X\nTuve una lesión angular en la rodilla. Soy responsable.",
    "Ready to go the extra mile. Team player.",
    "Trabajé de repartidora en Olva Express, conducía con cuidado.",
    "Viajé a Java y a Swift Current. Me gusta la primavera (spring).",
])
def test_terminos_ambiguos_fuera_de_seccion_tecnica_no_son_tecnologias(texto):
    assert _perfil(texto).technologies == []


def test_terminos_ambiguos_en_seccion_tecnica_si_cuentan():
    assert {"Go", "Java", "Spring"} <= set(_perfil("Habilidades\nGo, Java, Spring").technologies)


def test_actualidad_depende_solo_de_hoy():
    cv = "Experiencia\nPracticante, enero 2026 - actualidad (Python)"
    assert perfil_determinista(cv, hoy=date(2026, 3, 1)).experience_months == 3
    assert perfil_determinista(cv, hoy=date(2026, 6, 1)).experience_months == 6


# --- Vuelta 2 del revisor -----------------------------------------------------------------------


def test_el_respaldo_corre_tambien_por_desesgar():
    from nomos.debias.determinista import llm_determinista
    from nomos.debias.pipeline import desesgar

    cv = ("Ana Ficticia Quispe\nana.ficticia@correo.example\n987 654 321\nTrabajé en una empresa de "
          "reparto de enero 2023 a diciembre 2023 haciendo una API con FastAPI y PostgreSQL.")
    perfil = desesgar(cv, llm_determinista, use_ner=False).perfil
    assert perfil.experience_months == 12 and "FastAPI" in perfil.technologies


def test_una_tecnologia_en_mayusculas_no_es_encabezado():
    assert _perfil("Habilidades\nPython\nSQL\nAWS\nDocker").technologies == ["Python", "SQL", "AWS", "Docker"]
