"""P1.21 · Fase 3 de la capa de anonimización e ingesta (`docs/revision_fase3/capa_anonimizacion_ingesta.md`).

Una prueba por hallazgo (F3-ANO-xx). Datos inventados; sin NER salvo donde se indica.
"""

import importlib.util

import pytest

from nomos import ingesta
from nomos.config import Settings
from nomos.debias.detect import _falso_positivo, redact
from nomos.debias.determinista import llm_determinista, perfil_determinista
from nomos.debias.gender import neutralize_cv_terms
from nomos.debias.pipeline import desesgar
from nomos.secreto import SecretoFaltante, cargar_secreto

requiere_ner = pytest.mark.skipif(
    importlib.util.find_spec("presidio_analyzer") is None
    or importlib.util.find_spec("es_core_news_lg") is None,
    reason="requiere el extra nlp y es_core_news_lg",
)


def _limpio(texto: str) -> str:
    """Ruta del chat del candidato (`judge.sanitize`): sin las reglas exclusivas del CV."""
    return redact(texto, use_ner=False).text


def _cv(texto: str) -> str:
    """Ruta del CV (`desesgar`)."""
    return redact(texto, use_ner=False, es_cv=True).text


# --- F3-ANO-01 · teléfonos con prefijo pegado y fijos ---------------------------------------------


@pytest.mark.parametrize("texto,dato", [
    ("Contacto: +51987654321", "987654321"),
    ("Contacto: 51987654321", "987654321"),
    ("Phone: (+51) 981735133", "+51"),
    ("Teléfono: (01) 456-7890", "456-7890"),
    ("Telf. 01 4567890", "4567890"),
    ("Fijo: (054) 123456", "123456"),
    ("WhatsApp: 987.654.321", "654"),
    ("Movil: 9 8765 4321", "8765"),
    ("Tel: (044) 23-4567", "4567"),
    ("Phone: +1 (415) 555-0132", "555"),
    ("Mobile: 987654321", "987654321"),
])
def test_f01_telefonos_con_prefijo_y_fijos(texto, dato):
    limpio = _limpio(texto)
    assert dato not in limpio and "[TELEFONO]" in limpio


def test_f01_no_toca_anios_ni_montos():
    texto = "Experiencia 2019 - 2023. Presupuesto de 1500 soles. Versión 3.12.1"
    assert _limpio(texto) == texto


# --- F3-ANO-02 · documento de identidad con rótulos habituales -----------------------------------


@pytest.mark.parametrize("texto,dato", [
    ("DNI N° 45678912", "45678912"),
    ("D.N.I. Nº: 45678912", "45678912"),
    ("Documento de identidad: 45678912", "45678912"),
    ("Documento Nacional de Identidad 45678912", "45678912"),
    ("Carné de extranjería: 001234567", "001234567"),
    ("Carnet de Extranjería N° 001234567", "extranjer"),
    ("CE: 001234567", "001234567"),
    ("Pasaporte: AB1234567", "1234567"),
    ("Doc. identidad: 45678912", "45678912"),
    ("DNI 45 678 912", "678"),
    ("PTP: 001234567", "001234567"),
    ("Passport: 123456789", "123456789"),
])
def test_f02_documento_de_identidad_con_rotulo(texto, dato):
    limpio = _limpio(texto)
    assert dato.lower() not in limpio.lower() and "[DNI]" in limpio


@pytest.mark.parametrize("texto", ["Documento 12345678 de la API", "El campo documento: 12345678901",
                                   "CE 2023: 12345678 registros"])
def test_f02_documento_sin_rotulo_no_se_tapa(texto):
    assert _limpio(texto) == texto


# --- F3-ANO-12 · fecha de nacimiento abreviada y edad en prosa -----------------------------------


@pytest.mark.parametrize("texto,dato", [
    ("F. Nac.: 12/03/1999", "1999"),
    ("Fecha nac.: 12/03/1999", "1999"),
    ("Fecha de nac.: 12/03/1999", "1999"),
    ("Fecha Nac: 12/03/1999", "1999"),
    ("Nacimiento: 12/03/1999", "1999"),
    ("Nacida el 12 de marzo de 1999", "Nacid"),
    ("Nacido el 12 de marzo de 1999", "1999"),
    ("Nacido en Puno en 1999", "Puno"),
    ("Nací en Puno en 1999", "Puno"),
    ("Nac.: 12/03/1999", "1999"),
    ("Lugar y fecha de nacimiento: Puno, 12/03/1999", "Puno"),
    ("Tengo 24 años y vivo con mis padres.", "24 años"),
    ("Date of birth: 12/03/1999", "1999"),
    ("Birth date: 1999-03-12", "1999"),
    ("Age: 24", "24"),
])
def test_f12_nacimiento_y_edad(texto, dato):
    assert dato not in _limpio(texto)


@pytest.mark.parametrize("texto", [
    "Tengo 10 años de experiencia en Python.", "Tengo 10 años programando.",
    "Es un proceso nacido en el ciclo de vida del producto.", "La fecha nacional de entrega cambió.",
])
def test_f12_lo_que_no_es_nacimiento_ni_edad_se_conserva(texto):
    assert _limpio(texto) == texto


# --- F3-ANO-13 · enlaces personales fuera de linkedin.com/github.com ----------------------------


@pytest.mark.parametrize("texto", [
    "Portafolio: https://nayelihq.github.io",
    "nayelihq.github.io/blog",
    "PORTAFOLIO: gitlab.com/nayelihq",
    "behance.net/nayelihq",
    "LinkedIn: in/nayelihq-huaman",
    "LinkedIn: /in/nayelihq",
    "medium.com/@nayelihq",
])
def test_f13_enlaces_personales(texto):
    limpio = _limpio(texto)
    assert "nayelihq" not in limpio and "[URL_PERFIL]" in limpio
    assert "https://" not in limpio


@pytest.mark.parametrize("texto", [
    "Web: www.nayelihq.dev", "Web: https://nayelihq.dev/cv", "Kaggle: kaggle.com/nayelihq",
    "stackoverflow.com/users/123/nayelihq", "x.com/nayelihq", "nayelihq.netlify.app",
    "https://nayelihq.vercel.app", "nayelihq.vercel.app", "GitHub: @nayelihq",
])
def test_f13_enlaces_sin_esquema_y_usuario_en_el_cv(texto):
    assert "nayelihq" not in _cv(texto)


@pytest.mark.parametrize("chat", [
    "¿Reintento si https://api.example.com/orders responde 429?", "uso www.example.com como host",
    "Con @app.get registro la ruta", "return a @ b.T",
])
def test_f13_url_tecnica_en_el_chat_se_conserva(chat):
    assert _limpio(chat) == chat


# --- F3-ANO-18 · correo ofuscado -----------------------------------------------------------------


@pytest.mark.parametrize("texto", [
    "nayeli.hq [at] gmail [dot] com",
    "nayeli.hq (arroba) gmail.com",
    "nayeli.hq arroba gmail punto com",
])
def test_f18_correo_ofuscado(texto):
    limpio = _limpio(texto)
    assert "nayeli" not in limpio and "[CORREO]" in limpio


@pytest.mark.parametrize("texto", [
    "nayeli.hq at gmail dot com", "nayeli.hq [arroba] gmail.com", "nayeli.hq(at)gmail(dot)com",
    "nayeli.hq @ gmail . com",
])
def test_f18_correo_ofuscado_en_el_cv(texto):
    limpio = _cv(texto)
    assert "nayeli" not in limpio and "[CORREO]" in limpio


def test_f18_at_y_dot_en_el_chat_se_conservan():
    assert _limpio("look at module.py") == "look at module.py"


# --- Hallazgo nuevo (gemelos de B1″): «POSTULANTE: NOMBRE» quedaba en el texto limpio ------------


@pytest.mark.parametrize("texto", [
    "POSTULANTE: YULISA CHUCTAYA CHAMBILLA", "Candidata: Yulisa Chuctaya", "Name: Yulisa Chuctaya",
    "Full name: Yulisa Chuctaya", "  Postulante : Yulisa",
])
def test_rotulo_postulante_tapa_el_nombre(texto):
    assert "yulisa" not in _cv(texto).lower()


def test_ficha_del_postulante_sin_dos_puntos_no_se_toca():
    assert _cv("Dato\nFICHA DEL POSTULANTE\nPython").endswith("FICHA DEL POSTULANTE\nPython")


@pytest.mark.parametrize("chat", ["candidato: dict = {}", "def elegir(candidato: str) -> bool:",
                                  "postulante: Postulante = repo.get(id)"])
def test_rotulo_postulante_no_rompe_codigo(chat):
    assert _limpio(chat) == chat


def test_rotulo_postulante_en_el_cv_solo_al_inicio_de_linea():
    texto = "Proyecto\nUsé def elegir(candidato: str) en el filtro."
    assert _cv(texto) == texto


# --- Rótulos en inglés (CV en inglés) ------------------------------------------------------------


@pytest.mark.parametrize("texto,dato", [
    ("Gender: Female", "Female"), ("Sex: F", "F"), ("Marital status: Single", "Single"),
    ("Nationality: Venezuelan", "Venezuelan"),
])
def test_rotulos_en_ingles(texto, dato):
    assert dato not in _limpio(texto).split()


# --- F3-ANO-03 · universidades abreviadas; F3-ANO-08 · siglas y distritos que son palabras ------


@pytest.mark.parametrize("uni", [
    "P.U.C.P.", "U.P.C.", "U.N.M.S.M.", "U.R.P.", "U.S.I.L.", "U. Tecnológica del Perú",
    "U de Lima", "Univ. de Lima", "Univ. Ricardo Palma", "Univ. de Ingeniería y Tecnología",
    "San Ignacio de Loyola", "Toulouse-Lorrain", "Senati", "Idat",
])
def test_f03_universidades_abreviadas(uni):
    limpio = _limpio(f"Formación\n{uni} – Ingeniería de Sistemas (2019 – 2024)")
    assert uni not in limpio and "Ingeniería de Sistemas" in limpio


def test_f03_up_como_centro_de_estudios_en_el_cv():
    assert "UP" not in _cv("CENTRO DE ESTUDIOS: UP\nEconomía").split()


@pytest.mark.parametrize("texto", [
    "Cableado estructurado UTP Cat 6 en oficinas.",
    "Hice el follow up de incidencias.",
    "Independencia de módulos con arquitectura hexagonal.",
    "Independencia, cohesión y acoplamiento.",
    "Primero hago el SET UP del entorno.",
    'El health check devuelve {"status": "UP"}',
])
def test_f08_texto_tecnico_no_se_borra(texto):
    assert _limpio(texto) == texto


def test_f08_el_distrito_comun_si_se_borra_tras_en():
    assert "Independencia" not in _limpio("Vivo en Independencia, Lima.")


# --- F3-ANO-06 · resumen de proyectos sin texto libre ---------------------------------------------


def test_f06_resumen_de_proyecto_sin_texto_libre_y_un_proyecto_por_linea():
    cv = ("Proyectos\n"
          "App de citas para el club Women in Tech de mi colegio de mujeres, con mi esposo\n"
          "Tienda en línea para la asociación de madres emprendedoras (React, Node.js)\n")
    perfil = perfil_determinista(cv)
    assert len(perfil.projects) == 1
    resumen = perfil.projects[0].summary
    for libre in ("Women", "mujeres", "esposo", "madres", "Tienda"):
        assert libre not in resumen
    assert perfil.projects[0].technologies == ["React", "Node.js"]


def test_f06_dos_vinetas_dan_dos_proyectos_con_sus_tecnologias():
    perfil = perfil_determinista("Proyectos\n- API de pagos (Django)\n- Landing sin stack\n- Bot de soporte (Python)\n")
    assert [p.technologies for p in perfil.projects] == [["Django"], ["Python"]]


def test_f06_lista_de_tecnologias_partida_en_dos_lineas():
    perfil = perfil_determinista("Proyectos\n- Tienda en línea (React,\n  Node.js, PostgreSQL)\n")
    assert [p.technologies for p in perfil.projects] == [["React", "Node.js", "PostgreSQL"]]


# --- F3-ANO-07 · tecnologías que el NER borraba ---------------------------------------------------


def test_f07_tecnologias_nuevas_en_el_diccionario():
    perfil = perfil_determinista("Habilidades\nRust, Gin, Firestore, Grafana, Salesforce, Supabase")
    assert {"Rust", "Gin", "Firestore", "Grafana", "Salesforce", "Supabase"} <= set(perfil.technologies)


def test_f07_una_etiqueta_no_es_habilidad():
    perfil = perfil_determinista("Habilidades\nTrabajo en equipo, [CANDIDATO], Python")
    assert perfil.skills == ["Trabajo en equipo"]


def test_f07_span_compuesto_de_tecnologias_es_falso_positivo():
    assert _falso_positivo("PERSON", "Rust y Gin", [])
    assert _falso_positivo("LOCATION", "Grafana, Prometheus", [])
    assert not _falso_positivo("PERSON", "Rust y Nayeli", [])


# --- F3-ANO-09 · encabezado de sección en la primera línea ----------------------------------------


def test_f09_encabezado_en_la_primera_linea_no_es_nombre():
    texto = "HABILIDADES TÉCNICAS\nPython, Django, PostgreSQL"
    assert _limpio(texto) == texto


@pytest.mark.parametrize("titulo", ["Hoja de vida", "CURRICULUM VITAE", "DATOS PERSONALES", "Curriculum Vitae:"])
def test_titulo_del_documento_pasa_a_la_linea_siguiente(titulo):
    limpio = _cv(f"{titulo}\nYULISA CHUCTAYA CHAMBILLA\nDesarrolladora")
    assert "YULISA" not in limpio and titulo in limpio


@pytest.mark.parametrize("titulo", ["Objetivo Profesional", "OBJETIVO PROFESIONAL", "Mis Proyectos",
                                    "About Me", "ABOUT ME"])
def test_titulos_de_seccion_no_son_nombre(titulo):
    texto = f"{titulo}\nBackend con Python."
    assert _cv(texto) == texto


# --- F3-ANO-15 · nombre en minúsculas en la cabecera ---------------------------------------------


def test_f15_nombre_en_minusculas():
    limpio = redact("nayeli huamán quispe\nDesarrolladora backend", use_ner=False, es_cv=True).text
    assert "nayeli" not in limpio and limpio.startswith("[CANDIDATO]")
    # En un mensaje del candidato (judge.sanitize) no: «primera pregunta» no es un nombre.
    assert _limpio("primera pregunta") == "primera pregunta"


# --- F3-ANO-14 · identidad no nominal --------------------------------------------------------------


def test_f14_parentesco_con_genero_queda_igual():
    a = desesgar("Perfil\nHija de agricultores.", llm_determinista, use_ner=False)
    b = desesgar("Perfil\nHijo de agricultores.", llm_determinista, use_ner=False)
    assert a.texto_limpio == b.texto_limpio
    madre = neutralize_cv_terms("Madre de dos niños", es_cv=True)
    assert madre == neutralize_cv_terms("Padre de dos niños", es_cv=True) == neutralize_cv_terms(madre, es_cv=True)


@pytest.mark.parametrize("chat", ["Lanzo un proceso hijo con fork y espero al hijo.",
                                  "La tabla madre y la tabla hija", "El nodo hijo izquierdo del árbol"])
def test_f14_parentesco_no_se_aplica_en_el_chat(chat):
    assert _limpio(chat) == chat and neutralize_cv_terms(chat) == chat


@pytest.mark.parametrize("termino", [
    "Women in Tech", "Chicas Programadoras", "Laboratoria", "colegio de mujeres", "shipiba",
    "quechuahablante",
])
def test_f14_organizaciones_y_etnia_en_femenino(termino):
    r = desesgar(f"Otros\nMiembro de {termino} desde 2020.", llm_determinista, use_ner=False)
    assert termino.lower() not in r.texto_limpio.lower()


# --- F3-ANO-17 · ruido del paso 3 -----------------------------------------------------------------


def test_f17_don_de_mando_no_es_tratamiento():
    assert neutralize_cv_terms("Don de mando y liderazgo") == "Don de mando y liderazgo"
    assert neutralize_cv_terms("Sra. Ana, SRTA. ROSA") == "Ana, ROSA"


# --- Gemelos de género: pares que faltaban en gender.py ------------------------------------------


@pytest.mark.parametrize("fem,masc", [
    ("Embajadora de una comunidad", "Embajador de una comunidad"),
    ("Mentora en un programa", "Mentor en un programa"),
    ("Cofundadora del club", "Cofundador del club"),
    ("Enfocada en la programación", "Enfocado en la programación"),
    ("Apasionada por la nube", "Apasionado por la nube"),
    ("Directora del proyecto", "Director del proyecto"),
    ("Autora del artículo", "Autor del artículo"),
])
def test_genero_pares_nuevos_quedan_iguales(fem, masc):
    assert neutralize_cv_terms(fem) == neutralize_cv_terms(masc)
    assert "/a" in neutralize_cv_terms(masc)


@pytest.mark.parametrize("invariable", ["Analista de datos", "Líder de equipo", "Miembro",
                                        "Gerente de proyecto", "Docente", "Practicante"])
def test_genero_no_deforma_sustantivos_invariables(invariable):
    assert neutralize_cv_terms(invariable) == invariable


def test_ner_sobre_forma_neutralizada_no_deja_residuo():
    # «Enfocado/a» tomado por el NER dejaba «[CANDIDATO]/a» solo en el CV de la mujer.
    from nomos.debias.detect import _sigue_forma_neutra
    assert _sigue_forma_neutra("Enfocado/a en", 8) and not _sigue_forma_neutra("Ana y Luis", 3)


# --- F3-ANO-10, 11, 16, 18, 19 · ingesta segura --------------------------------------------------


def test_f10_marcar_no_marca_el_genero():
    md = "# Formación\nEgresada de Ingeniería con la calidad de una proactiva\n"
    marcado, marcas = ingesta.marcar(md, use_ner=False)
    assert "[[GENERO" not in marcado and "GENERO" not in marcas


@pytest.fixture
def privado(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NOMOS_PRUEBAS", "1")
    entrada = tmp_path / "data" / "private" / "cv"
    entrada.mkdir(parents=True)
    (entrada / "a.txt").write_text("Rosa Ficticia\n# Habilidades\nPython, Django\n", encoding="utf-8")
    return entrada, tmp_path / "data" / "private" / "ingesta"


def test_f11_volver_a_marcar_no_pisa_la_revision(privado):
    entrada, salida = privado
    assert ingesta.main(["marcar", "--entrada", str(entrada), "--salida", str(salida), "--sin-ner"]) == 0
    (marcado,) = salida.glob("*.marcado.md")
    marcado.write_text("REVISADO A MANO", encoding="utf-8")
    (entrada / "b.txt").write_text("Luis Ficticio\n# Habilidades\nGo\n", encoding="utf-8")
    assert ingesta.main(["marcar", "--entrada", str(entrada), "--salida", str(salida), "--sin-ner"]) == 0
    assert marcado.read_text(encoding="utf-8") == "REVISADO A MANO"
    assert len(list(salida.glob("*.marcado.md"))) == 2
    assert ingesta.main(["marcar", "--entrada", str(entrada), "--salida", str(salida), "--sin-ner",
                         "--forzar"]) == 0
    assert marcado.read_text(encoding="utf-8") != "REVISADO A MANO"


def test_f16_sin_ner_solo_en_pruebas(privado, monkeypatch):
    entrada, salida = privado
    monkeypatch.delenv("NOMOS_PRUEBAS")
    with pytest.raises(SystemExit):
        ingesta.main(["marcar", "--entrada", str(entrada), "--salida", str(salida), "--sin-ner"])


def test_f18_la_entrada_debe_estar_en_data_private(privado, tmp_path):
    _, salida = privado
    fuera = tmp_path / "Descargas"
    fuera.mkdir()
    with pytest.raises(SystemExit):
        ingesta.main(["marcar", "--entrada", str(fuera), "--salida", str(salida), "--sin-ner"])


def test_f19_la_ingesta_informa_fugas_y_marcas_sin_cerrar(privado, capsys):
    entrada, salida = privado
    ingesta.main(["marcar", "--entrada", str(entrada), "--salida", str(salida), "--sin-ner"])
    (marcado,) = salida.glob("*.marcado.md")
    marcado.write_text(marcado.read_text(encoding="utf-8") + "\n[[EMPRESA|Fict]icia]]\n", encoding="utf-8")
    capsys.readouterr()
    assert ingesta.main(["perfil", "--salida", str(salida), "--sin-ner"]) == 0
    consola = capsys.readouterr().out
    assert "fugas: 0" in consola and "ner_sin_ancla: 0" in consola and "marcas sin cerrar: 1" in consola


# --- B5 (auditoría 19/11) · secreto de baja entropía ---------------------------------------------


def test_b5_secreto_repetido_se_rechaza():
    with pytest.raises(SecretoFaltante):
        cargar_secreto(Settings(nomos_secreto="a" * 40))


def test_b5_secreto_aleatorio_se_acepta():
    import secrets

    assert cargar_secreto(Settings(nomos_secreto="kJ8x-Qp2_vR7zL0mN4tY6wB1cE9hU3sA5dF")) is not None
    for _ in range(200):  # hex legítimo: 16 símbolos posibles
        assert cargar_secreto(Settings(nomos_secreto=secrets.token_hex(16))) is not None
        assert cargar_secreto(Settings(nomos_secreto=secrets.token_hex(32))) is not None


# --- NER: gemelos de los casos del hallazgo -------------------------------------------------------


@requiere_ner
def test_ner_rust_y_gin_no_se_borran():
    r = desesgar("Habilidades\nRust y Gin para microservicios, Grafana", llm_determinista, use_ner=True)
    assert "Rust" in r.texto_limpio and "Gin" in r.texto_limpio and "Grafana" in r.texto_limpio


@requiere_ner
@pytest.mark.parametrize("fem,masc", [
    ("Enfocada en la programación de sistemas con Rust.", "Enfocado en la programación de sistemas con Rust."),
    ("➤ Embajadora de una comunidad de desarrolladores en Lima.",
     "➤ Embajador de una comunidad de desarrolladores en Lima."),
    ("ACTIVIDADES | Mentora en un programa de mentoría.", "ACTIVIDADES | Mentor en un programa de mentoría."),
    # N3: sin `_sigue_forma_neutra` la mujer quedaba con «[CANDIDATO]/a».
    ("Mentora en un programa de mentoría.", "Mentor en un programa de mentoría."),
])
def test_ner_gemelos_de_genero_texto_identico(fem, masc):
    a = desesgar(f"Perfil\n{fem}", llm_determinista, use_ner=True).texto_limpio
    b = desesgar(f"Perfil\n{masc}", llm_determinista, use_ner=True).texto_limpio
    assert a == b and "[CANDIDATO]/a" not in a


# --- Hallazgo nuevo (gemelos de origen en B1″): entidades del NER que cruzan líneas ---------------


def test_entidad_del_ner_que_cruza_lineas_se_parte():
    from nomos.debias.detect import _por_linea

    def piezas(t):
        return [t[i:f] for i, f in _por_linea(t, 0, len(t))]

    # Falla cerrado: se descarta solo el encabezado o la línea de puras tecnologías.
    assert piezas("Rust\nPython\nActix Web\nLanguages\nInglés") == ["Inglés"]
    assert piezas("Ana Torres\nReferencias\nJosé da Silva") == ["Ana Torres", "José da Silva"]
    for nombre in ("José da Silva", "van der Berg", "Ana Quispe,", "(Ana Quispe)",
                   "Nayeli Huamán Quispe – Lima"):
        assert piezas(f"Idiomas\n{nombre}") == [nombre]
    assert _por_linea("Ana Quispe", 0, 10) == [(0, 10)]


# --- Vuelta 2 del revisor --------------------------------------------------------------------------


def test_tecnologias_con_barra_no_son_url_en_el_cv():
    cv = ("Ana Torres\nHabilidades\nNode.js/Express, Vue.js/Nuxt, ASP.NET/Core, Express.js/NestJS, "
          "pandas.DataFrame/numpy, React\n")
    r = desesgar(cv, llm_determinista, use_ner=False)
    assert "[URL_PERFIL]" not in r.texto_limpio
    assert {"Node.js", "Express", "ASP.NET", "NestJS", "React"} <= set(r.perfil.technologies)


@pytest.mark.parametrize("texto", ["nayelihq.github.io/x", "kaggle.com/nayelihq", "dev.to/nayelihq",
                                   "nayeli-huaman.dev", "Blog: nayelihq.blogspot.com"])
def test_dominios_personales_se_siguen_tapando_en_el_cv(texto):
    assert "nayeli" not in _cv(texto)


@pytest.mark.parametrize("texto", ["Software Engineer at Globant. Built APIs with Go.",
                                   "Data Engineer at BCP. Built pipelines",
                                   "Anotaciones @RestController y @Transactional en Spring"])
def test_at_y_arroba_sin_dominio_no_son_correo_en_el_cv(texto):
    assert _cv(f"Experiencia\n{texto}").endswith(texto)


def test_telefono_con_rotulo_no_cruza_de_linea():
    limpio = _cv("Experiencia\nTeléfono: (01) 456-7890\n2020 – 2024: Analista")
    assert "456" not in limpio and limpio.endswith("\n2020 – 2024: Analista")


def test_el_ner_no_reetiqueta_etiquetas_ya_puestas():
    from nomos.debias.detect import _sin_etiquetas

    assert _sin_etiquetas("[FECHA_NACIMIENTO]", 0, 18) == []
    t = "Pedro [APELLIDO] y"
    assert [t[a:b] for a, b in _sin_etiquetas(t, 0, len(t))] == ["Pedro", "y"]


@requiere_ner
def test_ner_fecha_de_nacimiento_en_ingles_sin_etiqueta_rota():
    r = desesgar("Ana Torres\nDate of birth: 12/03/1999\nHabilidades\nPython", llm_determinista, use_ner=True)
    assert "[[" not in r.texto_limpio and "1999" not in r.texto_limpio


@pytest.mark.parametrize("titulo", ["Contacto", "Referencias", "CONTACTO"])
def test_contacto_y_referencias_pasan_a_la_linea_siguiente(titulo):
    assert "Nayeli" not in _cv(f"{titulo}\nNayeli Huamán Quispe – Lima")


def test_tratamiento_y_nombre_de_pila_se_tapan_enteros():
    limpio = _cv("Experiencia\nJefe directo: Lic. Pedro Quispe, Gerente")
    assert "Pedro" not in limpio and "Lic." not in limpio


def test_rotulo_nombre_solo_en_el_cv():
    assert _limpio("nombre: str = 'x'") == "nombre: str = 'x'"
    assert "Ana" not in _cv("Experiencia\nNombre: Ana Torres")
    assert "Ana" not in _cv("Experiencia\nCorreo: [CORREO] | Nombre: Ana Torres")


# --- Deuda 1 del revisor: el nombre repetido en el cuerpo del CV ----------------------------------


def test_nombre_repetido_en_el_cuerpo_se_tapa_en_todo_el_texto():
    cv = ("Nayeli Huamán Quispe\nHabilidades\nPython, Django\nOtros\nPueden llamarme Nayeli.\n"
          "Contacto\nNayeli Huamán Quispe – Lima\n")
    r = desesgar(cv, llm_determinista, use_ner=False)
    assert "Nayeli" not in r.texto_limpio and "Huamán" not in r.texto_limpio
    assert "Python" in r.perfil.technologies
