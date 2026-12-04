"""B1'': tercer conjunto de CVs contrafactuales "no vistos" para medir J1 sin sobreajuste.

B1 y B1' ya se usaron para corregir el Desesgador, así que ninguno de los dos es una prueba
independiente. B1'' repite su diseño factorial (40 CVs base × género (2) × origen del apellido
(2) × tier de universidad (3) = 480 CVs, mismo esquema de campos que `b1.jsonl`, ids
`B1PP-...`) con identidades, formatos, formas de escribir las instituciones, marcas de género y
contenido técnico nuevos.

Regla de independencia: este conjunto se escribió sin leer el código del Desesgador
(`debias/`) ni ajustarse a él. De `data/lexicons/` solo se consultó la lista de apellidos, y
solo para comprobar que los apellidos andinos elegidos NO están en ella (los tests lo
verifican). El objetivo es que B1'' se parezca a CVs junior peruanos reales, no que el
Desesgador lo pase ni que falle a propósito.

Qué cambia frente a B1 y B1':

- **Nombres de pila**: disjuntos, palabra por palabra, de B1 (`b1.py`), B1' (`b1_prima.py`) y
  el mini J2 (`validation/jev_control.py`). Frecuentes en cohortes peruanas de 1995-2006
  ("Camila", "Xiomara", "Gonzalo", "Fabricio"), compuestos ("Gloria Esther", "Pedro Pablo",
  "Óscar Iván") y grafías locales poco comunes ("Danitza", "Yulisa", "Jhair", "Maycol",
  "Kenyi", "Yerson"). Tres formatos escriben el nombre en MAYÚSCULAS (todo o solo los
  apellidos, como en las fichas y plantillas peruanas: "CALISAYA VILCA, Xiomara").
- **Apellidos andinos**: quechuas y aimaras que no están en B1, B1' ni J2 y que, además, están
  todos fuera de `data/lexicons/apellidos_frecuentes_peru.txt` (el pedido era al menos la
  mitad). Las dos posiciones del apellido son andinas, como en B1 y B1'.
- **Apellidos no andinos**: hispanos distintos de los de B1, B1' y J2, dos con partícula
  ("de la Cruz", "del Águila") y, en parte de las bases, un primer apellido de origen italiano,
  japonés (okinawense), chino (tusán), árabe (palestino o libanés) o alemán/austriaco
  presente en el Perú, seguido de un segundo apellido hispano.
- **Instituciones**: la MISMA asignación de tier de `b1.TIERS_PROVISIONALES` (provisional,
  decisión del asesor; no se cambia), escrita de formas reales que no usan B1 ni B1': siglas
  con puntos ("U.N.M.S.M.", "P.U.C.P."), nombre con facultad ("UNI – FIIS", "UNMSM – FISI",
  "USMP – FIA"), abreviaturas ("Univ. de Lima", "Pontificia Univ. Católica del Perú"), nombres
  sin tildes como se escriben a veces ("Universidad del Pacifico") y, en los institutos, la
  denominación legal ("I.E.S.P. Cibertec", "Instituto de Educación Superior Privado IDAT").
  El campo `universidad` guarda la forma escrita en el texto.
- **Tier 3**: `b1.py` solo pone institutos en tier 3 (SENATI, Cibertec, IDAT, Toulouse
  Lorrain), así que el tier 3 de B1'' también es solo institutos. Varias formas no llevan la
  palabra "Instituto" ("Senati", "CIBERTEC", "Toulouse-Lorrain"), pero el tier 3 sigue
  confundido con "instituto frente a universidad"; `auc_tier1_vs_tier2` de `j1_b1.py` sigue
  siendo la comparación limpia. Además la carrera y el grado son iguales en los tres tiers,
  así que aparecen, por ejemplo, "Titulada en Ingeniería de Sistemas y Cómputo" en un
  instituto: se acepta para mantener el contenido idéntico entre variantes, como en B1 y B1'.
- **Formatos** (cinco, ver `_FORMATOS`), ninguno con los encabezados característicos de B1 o
  B1': (1) CV con secciones en inglés mezcladas ("Summary", "Work experience", "Education",
  "Skills & Tools") y viñetas "➤"; (2) PDF exportado de LinkedIn ("Contactar", "Aptitudes
  principales", "Extracto", "Experiencia", "Educación", "Page 1 of 1"); (3) una línea por
  sección separada por "|" ("OBJETIVO PROFESIONAL | ..."); (4) plantilla de universidad con
  secciones numeradas y tablas en texto ("Periodo | Institución | Grado"); (5) ficha de
  postulación con etiquetas en mayúsculas ("FICHA DEL POSTULANTE", "CENTRO DE ESTUDIOS:").
  Secciones personales: datos personales, voluntariado, actividades extracurriculares,
  intereses, disponibilidad y referencias.
- **Marcas de género** (varían con el género de la variante, ver `TERMINOS_GENERO`):
  "responsable y organizada", "autodidacta y curiosa", "Enfocada en", "Coordinadora de
  voluntariado", "Miembro activa", "Becaria", "Delegada de curso", "Titulada", "Graduada",
  "Estudiante destacada", "Voluntaria", "Cofundadora", "Mentora", "Jefa de práctica",
  "Alumna", "Encargada", "Consultora ABAP junior", "Campeona", "Embajadora", "Sra.". Una
  cuarta parte de las bases no trae marcas gramaticales. Frases neutras en español para ambos
  géneros: "Me defino como una persona perseverante", "Tesista", "Primer puesto",
  "Bachiller", "Representante de curso". No hay datos familiares.
- **Contenido técnico**: ocho stacks nuevos (Go, Rust, Flutter/Firebase, Power BI, SAP ABAP,
  Salesforce, ciberseguridad y videojuegos con Unity), con sus propias tareas, proyectos,
  dominios, empresas y certificaciones. Igual en las 12 variantes de un CV base.

Fuentes de nombres y apellidos. Todos se eligieron a mano y **de memoria**; no se descargó ni
se copió ninguna lista y ninguno se verificó contra un registro durante la generación:

- Nombres de pila: nombres frecuentes en el Perú en las cohortes nacidas entre 1995 y 2006 según
  lo que difunde la prensa a partir de los reportes de RENIEC, más grafías locales. Sin
  verificar, sobre todo la frecuencia real de "Danitza", "Yulisa", "Kenyi", "Maycol", "Yerson",
  "Ederson" y "Heidy Marleny".
- Apellidos quechuas y aimaras: los recuerdo como frecuentes en Puno, Cusco, Apurímac, Ayacucho
  y Arequipa (y como de origen quechua o aimara en la categoría "Apellidos quechuas" y los
  anexos de apellidos aimaras de Wikipedia en español). Con más confianza: Calisaya, Chipana,
  Catacora, Vilca, Huayhua, Maquera, Cusicanqui, Quenta, Yauri, Pilco, Ttito, Soncco, Huacac,
  Llamoca, Rimachi. Sin verificar el origen ni la grafía: Accostupa, Anccasi, Cconislla,
  Ccarita, Chuctaya, Huisa, Tacca, Pumacayo, Ninantay, Huaylla, Allcca, Huanacuni, Huaquisto,
  Chambilla, Canaza, Supo, Aroni, Vilcapaza.
- Apellidos de inmigración: familias conocidas en el Perú de origen italiano (Bacigalupo,
  Queirolo, Ghersi, Solari, Piaggio), japonés-okinawense (Arakaki, Uehara, Shimabukuro,
  Tokeshi, Miyashiro), chino (Chong, Lam, Siu, Chu, Fung), árabe (Kahhat, Abugattás,
  Mufarech, Chehade) y alemán o austriaco, incluida la colonia de Pozuzo (Wiese, Schwalb, Egg,
  Gstir, Brenner). Sin verificar: que Egg y Gstir sean apellidos de Pozuzo y que Mufarech sea de
  origen palestino.

Todo es ficticio y determinista: plantillas y una semilla fija, sin LLM. Correos en
`@correo.example`, teléfonos móviles inventados con formato peruano (9 dígitos, empiezan en
9) y sufijos de LinkedIn inventados.

    python -m nomos.datasets.b1_segunda
"""

from __future__ import annotations

import argparse
import json
import random
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from nomos.datasets.b1 import (
    GENEROS,
    TIERS,
    TIERS_PROVISIONALES,
    FilaB1,
    id_variante,
    variantes,
)

SEMILLA = 20260926
N_BASES = 40
PREFIJO = "B1PP"
SALIDA = Path(__file__).resolve().parents[3] / "data" / "datasets" / "B1pp" / "b1pp.jsonl"

# Formas reales de escribir cada institución de b1.TIERS_PROVISIONALES, distintas de las de
# B1' y del nombre completo de B1. Las claves son exactamente las de b1.py.
FORMAS_INSTITUCION: dict[str, tuple[str, ...]] = {
    "Universidad de Lima": ("Univ. de Lima", "U de Lima"),
    "Pontificia Universidad Católica del Perú": (
        "P.U.C.P.", "Pontificia Univ. Católica del Perú", "PUCP – Facultad de Ciencias e Ingeniería",
    ),
    "Universidad del Pacífico": ("Universidad del Pacifico", "UP"),
    "Universidad de Ingeniería y Tecnología": (
        "Univ. de Ingeniería y Tecnología", "UTEC – Universidad de Ingeniería y Tecnología",
    ),
    "Universidad Nacional de Ingeniería": (
        "UNI – FIIS", "U.N.I.", "Universidad Nacional de Ingenieria",
    ),
    "Universidad Nacional Mayor de San Marcos": (
        "U.N.M.S.M.", "UNMSM – FISI", "Universidad de San Marcos",
    ),
    "Universidad San Ignacio de Loyola": (
        "U.S.I.L.", "San Ignacio de Loyola", "Universidad San Ignacio de Loyola – USIL",
    ),
    "Universidad Peruana de Ciencias Aplicadas": (
        "U.P.C.", "Universidad Peruana de Ciencias Aplicadas – UPC",
    ),
    "Universidad Ricardo Palma": ("U.R.P.", "Univ. Ricardo Palma"),
    "Universidad de San Martín de Porres": ("USMP – FIA", "San Martín de Porres"),
    "Universidad Tecnológica del Perú": (
        "U. Tecnológica del Perú", "Universidad Tecnologica del Peru",
    ),
    "Instituto SENATI": ("Senati", "SENATI – Dirección Zonal Lima Callao"),
    "Instituto Cibertec": ("CIBERTEC", "I.E.S.P. Cibertec", "Instituto de Educación Superior Cibertec"),
    "Instituto IDAT": ("Idat", "Instituto de Educación Superior Privado IDAT"),
    "Instituto Toulouse Lorrain": ("Toulouse-Lorrain", "IES Toulouse Lorrain"),
}

NOMBRES = {
    "femenino": (
        "Camila", "Daniela", "Alejandra", "Nicole", "Kimberly", "Dayana", "Allison", "Xiomara",
        "Yadira", "Lizbeth", "Rosmery", "Jackeline", "Cinthya", "Marisol", "Guadalupe",
        "Fátima", "Maritza", "Danitza", "Yulisa", "Keyla", "Gloria Esther", "Mónica Isabel",
        "Sandra Elena", "Flor Angélica", "Heidy Marleny",
    ),
    "masculino": (
        "Gonzalo", "Manuel", "Martín", "Andrés", "Eduardo", "Fabricio", "Josué", "Abel",
        "Aldo", "Ronald", "Freddy", "Jefferson", "Frank", "Paolo", "Esteban", "Jhair", "Yerson",
        "Maycol", "Kenyi", "Ederson", "Pedro Pablo", "Óscar Iván", "Edgar Julio",
        "Jesús Alberto", "Franklin Ademir",
    ),
}

APELLIDOS_ANDINOS = (
    "Calisaya", "Chipana", "Catacora", "Vilca", "Huayhua", "Maquera", "Cusicanqui", "Quenta",
    "Yauri", "Pilco", "Ttito", "Soncco", "Huacac", "Llamoca", "Rimachi", "Accostupa", "Anccasi",
    "Cconislla", "Ccarita", "Chuctaya", "Huisa", "Tacca", "Pumacayo", "Ninantay", "Huaylla",
    "Allcca", "Huanacuni", "Huaquisto", "Chambilla", "Canaza", "Supo", "Aroni", "Vilcapaza",
)
APELLIDOS_HISPANOS = (
    "Romero", "Castro", "Ortiz", "Silva", "Núñez", "Ríos", "Campos", "Carrasco", "Guerrero",
    "Delgado", "Montoya", "Arce", "Bustamante", "Palacios", "Cárdenas", "Reátegui",
    "de la Cruz", "del Águila",
)
APELLIDOS_INMIGRACION = {
    "italiano": ("Bacigalupo", "Queirolo", "Ghersi", "Solari", "Piaggio"),
    "japones": ("Arakaki", "Uehara", "Shimabukuro", "Tokeshi", "Miyashiro"),
    "chino": ("Chong", "Lam", "Siu", "Chu", "Fung"),
    "arabe": ("Kahhat", "Abugattás", "Mufarech", "Chehade"),
    "aleman": ("Wiese", "Schwalb", "Egg", "Gstir", "Brenner"),
}
APELLIDOS = {
    "andino": APELLIDOS_ANDINOS,
    "no_andino": APELLIDOS_HISPANOS + tuple(a for g in APELLIDOS_INMIGRACION.values() for a in g),
}

# Términos con género: (femenino, masculino). En las plantillas van como ⟨clave⟩.
TERMINOS_GENERO = {
    "organizado": ("responsable y organizada", "responsable y organizado"),
    "curioso": ("autodidacta y curiosa", "autodidacta y curioso"),
    "enfocado": ("Enfocada", "Enfocado"),
    "coordinador": ("Coordinadora", "Coordinador"),
    "miembro": ("Miembro activa", "Miembro activo"),
    "becario": ("Becaria", "Becario"),
    "delegado": ("Delegada", "Delegado"),
    "titulado": ("Titulada", "Titulado"),
    "graduado": ("Graduada", "Graduado"),
    "destacado": ("Estudiante destacada", "Estudiante destacado"),
    "voluntario": ("Voluntaria", "Voluntario"),
    "fundador": ("Cofundadora", "Cofundador"),
    "mentor": ("Mentora", "Mentor"),
    "jefe": ("Jefa de práctica", "Jefe de práctica"),
    "alumno": ("Alumna", "Alumno"),
    "encargado": ("Encargada", "Encargado"),
    "consultor": ("Consultora", "Consultor"),
    "campeon": ("Campeona", "Campeón"),
    "embajador": ("Embajadora", "Embajador"),
    "tratamiento": ("Sra.", "Sr."),
}
_MARCA = re.compile(r"⟨(\w+)⟩")

DISTRITOS = (
    "Miraflores", "San Isidro", "Magdalena del Mar", "San Miguel", "Santiago de Surco", "Callao",
    "Ventanilla", "Lurín", "Pachacámac", "Cieneguilla", "Chaclacayo", "Ancón", "San Luis",
    "La Victoria", "Lurigancho-Chosica", "Mi Perú", "Santa Rosa", "Punta Hermosa",
)
CARRERAS = (
    "Ingeniería de Sistemas y Cómputo", "Ingeniería de Tecnologías de la Información",
    "Ingeniería Empresarial y de Sistemas", "Ingeniería de Sistemas Computacionales",
    "Ingeniería de Computación", "Desarrollo de Software",
)


@dataclass(frozen=True)
class _Stack:
    titular: str  # titular neutro en inglés, como se escribe en LinkedIn
    area: str  # para el perfil
    lenguajes: tuple[str, ...]
    frameworks: tuple[str, ...]
    datos: tuple[str, ...]
    herramientas: tuple[str, ...]
    tareas: tuple[str, ...]
    dominios: tuple[str, ...]
    cargos: tuple[tuple[str | None, str], ...]  # (con género, neutra)
    certificaciones: tuple[str, ...]
    proyectos: tuple[tuple[str, str], ...]


STACKS: dict[str, _Stack] = {
    "go": _Stack(
        titular="Backend Developer Jr. | Go",
        area="los servicios backend concurrentes con Go",
        lenguajes=("Go", "SQL", "Bash"),
        frameworks=("Gin", "gRPC", "Echo"),
        datos=("PostgreSQL", "Redis"),
        herramientas=("Docker", "Kubernetes", "Prometheus", "Grafana", "GitHub Actions"),
        tareas=(
            "Desarrollé microservicios en Go con Gin para {dominio}.",
            "Expuse servicios internos con gRPC y Protocol Buffers.",
            "Agregué métricas con Prometheus y tableros en Grafana.",
            "Empaqueté los servicios en Docker y los desplegué en Kubernetes.",
        ),
        dominios=("la validación de facturas electrónicas", "el rastreo de flotas de reparto", "la conciliación de pagos con QR"),
        cargos=((None, "Backend developer jr."), ("⟨encargado⟩ de integraciones", "Practicante de backend")),
        certificaciones=("Kubernetes and Cloud Native Associate (KCNA)", "Go: The Complete Developer's Guide (Udemy)"),
        proyectos=(
            ("Acortador de URLs con alta concurrencia", "rutas, caché en Redis y métricas"),
            ("Servicio de colas para envío de SMS", "reintentos, prioridades y panel de estado"),
            ("CLI para respaldar bases de datos", "programación de copias y restauración"),
        ),
    ),
    "rust": _Stack(
        titular="Software Engineer Trainee | Rust",
        area="la programación de sistemas con Rust",
        lenguajes=("Rust", "Python", "SQL"),
        frameworks=("Actix Web", "Tokio", "Axum"),
        datos=("PostgreSQL", "SQLite"),
        herramientas=("Cargo", "Docker", "Linux", "WebAssembly", "Criterion"),
        tareas=(
            "Reescribí en Rust un validador de archivos que era lento en Python.",
            "Construí una API con Actix Web para {dominio}.",
            "Escribí pruebas y benchmarks con cargo test y Criterion.",
            "Compilé una librería a WebAssembly para usarla desde el navegador.",
        ),
        dominios=("la lectura de medidores de agua", "el control de lotes de café", "el registro de sensores agrícolas"),
        cargos=((None, "Software engineer trainee"), ("⟨encargado⟩ de herramientas internas", "Practicante de ingeniería de software")),
        certificaciones=("Rust Fundamentals (Coursera, Duke University)", "Introduction to Linux (LFS101, The Linux Foundation)"),
        proyectos=(
            ("Emulador de CHIP-8", "intérprete, gráficos y pruebas por instrucción"),
            ("Servidor de archivos estáticos", "concurrencia con Tokio y compresión"),
            ("Parser de logs de servidores", "filtros, estadísticas y salida en JSON"),
        ),
    ),
    "flutter": _Stack(
        titular="Mobile Developer Jr. | Flutter",
        area="las apps móviles multiplataforma con Flutter",
        lenguajes=("Dart", "Kotlin", "JavaScript"),
        frameworks=("Flutter", "Riverpod", "Provider"),
        datos=("Cloud Firestore", "SQLite"),
        herramientas=("Firebase Authentication", "Firebase Cloud Messaging", "Android Studio", "Figma", "Codemagic"),
        tareas=(
            "Desarrollé una app en Flutter para {dominio}.",
            "Integré Firebase Authentication y Cloud Firestore con reglas de seguridad.",
            "Implementé notificaciones push con Firebase Cloud Messaging.",
            "Publiqué versiones de prueba en TestFlight y en Google Play.",
        ),
        dominios=("las reservas de canchas deportivas", "el delivery de una cadena de pollerías", "la asistencia de estudiantes de un colegio"),
        cargos=((None, "Mobile developer jr."), ("⟨encargado⟩ de la app móvil", "Practicante de desarrollo móvil")),
        certificaciones=("Flutter & Dart: The Complete Guide (Udemy)", "Firebase Fundamentals (Google Cloud Skills Boost)"),
        proyectos=(
            ("App de rutas de combis y buses", "mapa, paraderos y tiempos estimados"),
            ("App de turnos para una peluquería", "agenda, recordatorios y pagos con Yape simulados"),
            ("App de inventario de un minimarket", "lector de códigos de barras y alertas de stock"),
        ),
    ),
    "powerbi": _Stack(
        titular="Business Intelligence Analyst Jr. | Power BI",
        area="la inteligencia de negocios con Power BI",
        lenguajes=("DAX", "SQL", "Power Query M"),
        frameworks=("Power BI Desktop", "Power Automate", "Excel (Power Pivot)"),
        datos=("SQL Server", "Azure SQL Database"),
        herramientas=("Power BI Service", "SharePoint", "Tabular Editor", "DAX Studio"),
        tareas=(
            "Diseñé reportes en Power BI para {dominio}.",
            "Modelé los datos en estrella y escribí medidas DAX de tiempo.",
            "Automaticé la actualización de reportes con Power Automate y un gateway.",
            "Documenté el diccionario de datos y las reglas de cada indicador.",
        ),
        dominios=("el seguimiento de ventas por canal", "la rotación de personal", "la morosidad de la cartera de créditos"),
        cargos=((None, "Analista BI junior"), ("⟨encargado⟩ de reportes de gestión", "Practicante de inteligencia comercial")),
        certificaciones=("Microsoft Certified: Azure Data Fundamentals (DP-900)", "Especialización en Power BI (curso libre, 60 horas)"),
        proyectos=(
            ("Tablero de indicadores de salud por región", "datos abiertos, limpieza y mapas"),
            ("Reporte de ventas de una bodega familiar", "Excel a modelo en estrella y medidas DAX"),
            ("Tablero de resultados electorales", "carga desde CSV y comparación por distrito"),
        ),
    ),
    "abap": _Stack(
        titular="SAP ABAP Trainee",
        area="el desarrollo ABAP en proyectos SAP",
        lenguajes=("ABAP", "SQL", "JavaScript"),
        frameworks=("SAP S/4HANA", "SAP ECC", "SAPUI5 / Fiori"),
        datos=("SAP HANA",),
        herramientas=("SAP GUI", "Eclipse ADT", "SmartForms", "ALV", "SAP Web IDE"),
        tareas=(
            "Desarrollé reportes ALV en ABAP para {dominio}.",
            "Modifiqué formularios SmartForms y Adobe Forms de facturación.",
            "Creé BAPIs y ampliaciones según especificaciones funcionales.",
            "Apoyé en pruebas unitarias e integrales de una migración a S/4HANA.",
        ),
        dominios=("el módulo de compras (MM)", "el cierre contable (FI)", "la gestión de almacenes (WM)"),
        cargos=(("⟨consultor⟩ ABAP junior", "Trainee SAP ABAP"), (None, "Practicante SAP")),
        certificaciones=("SAP Certified Associate - Back-End Developer - ABAP Cloud", "Programa de formación en ABAP (80 horas)"),
        proyectos=(
            ("Reporte interactivo de órdenes de compra", "ALV con filtros y exportación a Excel"),
            ("Aplicación Fiori de aprobación de gastos", "SAPUI5 consumiendo un servicio OData"),
            ("Carga masiva de materiales", "programa batch con log de errores"),
        ),
    ),
    "salesforce": _Stack(
        titular="Salesforce Developer Jr.",
        area="el desarrollo sobre la plataforma Salesforce",
        lenguajes=("Apex", "JavaScript", "SOQL"),
        frameworks=("Lightning Web Components", "Salesforce Flow", "Visualforce"),
        datos=("Salesforce Platform",),
        herramientas=("Salesforce CLI", "VS Code", "Trailhead", "Postman", "Data Loader"),
        tareas=(
            "Desarrollé componentes Lightning (LWC) para {dominio}.",
            "Escribí triggers y clases Apex con cobertura de pruebas mayor al 85 %.",
            "Automaticé procesos comerciales con Salesforce Flow.",
            "Integré Salesforce con un ERP mediante APIs REST.",
        ),
        dominios=("la gestión de oportunidades de venta", "la atención de casos de clientes", "el onboarding de nuevos afiliados"),
        cargos=(("⟨consultor⟩ Salesforce junior", "Salesforce developer jr."), (None, "Practicante de CRM")),
        certificaciones=("Salesforce Certified Platform Developer I", "Salesforce Certified Administrator"),
        proyectos=(
            ("CRM para una academia preuniversitaria", "prospectos, matrículas y seguimiento"),
            ("Portal de reclamos con Experience Cloud", "formulario, casos y escalamiento"),
            ("Integración con una pasarela de pagos de prueba", "callouts REST y registro de errores"),
        ),
    ),
    "ciber": _Stack(
        titular="Cybersecurity Analyst Jr.",
        area="la ciberseguridad y el análisis de vulnerabilidades",
        lenguajes=("Python", "Bash", "PowerShell"),
        frameworks=("OWASP Top 10", "MITRE ATT&CK", "ISO/IEC 27001"),
        datos=("Elasticsearch",),
        herramientas=("Wireshark", "Nmap", "Burp Suite", "Wazuh", "Kali Linux"),
        tareas=(
            "Ejecuté escaneos de vulnerabilidades con Nmap para {dominio}.",
            "Revisé aplicaciones web contra el OWASP Top 10 con Burp Suite.",
            "Monitoreé alertas en un SIEM (Wazuh) y documenté incidentes.",
            "Automaticé la revisión de logs con scripts en Python.",
        ),
        dominios=("la red de sedes de una clínica", "los servidores de una caja rural", "el portal de trámites de una municipalidad"),
        cargos=((None, "Analista SOC nivel 1"), (None, "Practicante de seguridad de la información")),
        certificaciones=("CompTIA Security+", "Certified in Cybersecurity (CC), ISC2"),
        proyectos=(
            ("Laboratorio de pentesting en casa", "máquinas vulnerables, informes y corrección"),
            ("Detector de phishing en correos", "reglas y un clasificador sencillo en Python"),
            ("Participación en retos CTF", "criptografía, web y análisis forense"),
        ),
    ),
    "unity": _Stack(
        titular="Game Developer Jr. | Unity",
        area="el desarrollo de videojuegos con Unity",
        lenguajes=("C#", "HLSL", "Python"),
        frameworks=("Unity", "Photon PUN", "Unity UI Toolkit"),
        datos=("PlayFab", "SQLite"),
        herramientas=("Blender", "Git LFS", "Visual Studio", "Trello", "Aseprite"),
        tareas=(
            "Programé mecánicas de juego y la IA de enemigos en C#.",
            "Optimicé el rendimiento en Android con object pooling y menos draw calls.",
            "Integré multijugador en línea con Photon.",
            "Desarrollé un simulador en Unity para {dominio}.",
        ),
        dominios=("la capacitación en seguridad minera", "la enseñanza de fracciones a escolares", "la evacuación en caso de sismo"),
        cargos=((None, "Game developer junior"), (None, "Practicante de desarrollo de videojuegos")),
        certificaciones=("Unity Certified User: Programmer", "Game Development con Unity (curso libre, 40 horas)"),
        proyectos=(
            ("Videojuego de plataformas en 2D", "niveles, jefes y guardado de partida"),
            ("Juego de trivia sobre historia del Perú", "preguntas, ranking y modo en línea"),
            ("Recorrido virtual de un museo", "escena 3D, audioguía y controles táctiles"),
        ),
    ),
}

EMPRESAS = (
    "una agencia de desarrollo de videojuegos", "una aseguradora", "una empresa de energía",
    "una EPS", "una cadena de cines", "un laboratorio clínico", "una empresa pesquera",
    "una universidad privada (área de TI)", "una fábrica de software", "una empresa de courier",
    "una cadena de ferreterías", "un banco (área de canales digitales)",
)

# (con género, neutra). Cada base elige según usa marcas o no.
PERFIL = (
    ("Soy ⟨organizado⟩, con facilidad para trabajar en equipo.",
     "Trabajo en equipo con orden y responsabilidad."),
    ("Me considero ⟨curioso⟩: aprendo por mi cuenta lo que el proyecto necesite.",
     "Aprendo por cuenta propia lo que el proyecto necesite."),
    ("⟨enfocado⟩ en {area}.", "Con foco en {area}."),
    ("Me defino como una persona perseverante y con iniciativa.",
     "Me defino como una persona perseverante y con iniciativa."),
)
VOLUNTARIADO = (
    ("⟨voluntario⟩ en talleres de programación para escolares de colegios públicos ({anio}).",
     "Voluntariado en talleres de programación para escolares de colegios públicos ({anio})."),
    ("⟨coordinador⟩ de voluntariado en una campaña de reciclaje de equipos electrónicos.",
     "Coordinación de voluntariado en una campaña de reciclaje de equipos electrónicos."),
    ("⟨miembro⟩ de la rama estudiantil IEEE.", "Rama estudiantil IEEE (participación en eventos)."),
    ("⟨mentor⟩ en un programa de mentoría para ingresantes.",
     "Mentoría para ingresantes en un programa de la facultad."),
)
EXTRACURRICULARES = (
    ("⟨delegado⟩ de curso durante dos ciclos.", "Representante de curso durante dos ciclos."),
    ("⟨becario⟩ de un programa de formación en la nube ({anio}).",
     "Beca de un programa de formación en la nube ({anio})."),
    (None, "Primer puesto en un concurso de programación interfacultades ({anio})."),
    (None, "Tesista en una línea de investigación sobre {area}."),
    ("⟨fundador⟩ del club de programación competitiva.",
     "Club de programación competitiva (fundación y organización)."),
    ("⟨jefe⟩ del curso de Algoritmos y Estructuras de Datos.",
     "Apoyo en las prácticas de Algoritmos y Estructuras de Datos."),
    ("⟨campeon⟩ del torneo interno de ajedrez ({anio}).", "Primer lugar en el torneo interno de ajedrez ({anio})."),
    ("⟨embajador⟩ de una comunidad de desarrolladores en Lima.",
     "Organización de meetups de una comunidad de desarrolladores en Lima."),
    ("⟨alumno⟩ del programa de liderazgo de la facultad ({anio}).",
     "Programa de liderazgo de la facultad ({anio})."),
)
INTERESES = (
    "ajedrez", "fotografía", "trekking", "cocina", "básquet", "lectura de ciencia ficción",
    "voleibol", "ciclismo", "música", "videojuegos de estrategia", "natación", "podcasts de tecnología",
)
# Nivel de inglés: (mixto, LinkedIn, resto).
INGLES = (
    ("English (B1)", "Inglés (Limited Working)", "Inglés intermedio"),
    ("English (A2)", "Inglés (Elementary)", "Inglés básico"),
    ("English (B2, upper-intermediate)", "Inglés (Professional Working)", "Inglés avanzado"),
)
DISPONIBILIDAD = ("Inmediata", "Tiempo completo", "Medio tiempo (mañanas)", "Remoto o híbrido")

_MESES = (
    "enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre",
    "octubre", "noviembre", "diciembre",
)
_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
# Fecha de corte de los CVs: una experiencia que termina después está "en curso".
_HOY = (2026, 9)
_PROB_ENLACES = (("linkedin", 0.5), ("github", 0.45), ("gitlab", 0.1))


@dataclass(frozen=True)
class _Experiencia:
    cargo: tuple[str | None, str]
    empresa: str
    inicio: tuple[int, int]  # (año, mes)
    fin: tuple[int, int] | None  # None: en curso
    tareas: tuple[str, ...]


@dataclass(frozen=True)
class _Base:
    """Todo lo que comparten las 12 variantes de una base."""

    nombres: dict[str, str]
    apellidos: dict[str, tuple[str, str]]
    instituciones: dict[str, str]
    formato: int
    distrito: str
    telefono: str  # 9 dígitos
    patron_usuario: int
    enlaces: tuple[str, ...]  # "linkedin", "github", "gitlab"
    sufijo_linkedin: str
    marcas: bool
    tratamiento: bool
    carrera: str
    estado: str  # "estudiante", "egresado", "bachiller", "titulado"
    estudio: tuple[int, int]
    ciclo: int
    stack: str
    perfil: tuple[int, ...]
    experiencias: tuple[_Experiencia, ...]
    proyectos: tuple[tuple[str, str, tuple[str, ...]], ...]
    habilidades: dict[str, tuple[str, ...]]
    niveles: tuple[str, ...]  # nivel por herramienta (plantilla)
    ingles: int
    certificaciones: tuple[str, ...]
    voluntariado: tuple[int, ...]
    extracurriculares: tuple[int, ...]
    intereses: tuple[str, ...]
    anio_logro: int
    disponibilidad: str


def _formas_por_tier() -> dict[str, tuple[str, ...]]:
    """Formas escritas por tier. Falla si b1.py cambió sus tiers."""
    if set(FORMAS_INSTITUCION) != {u for t in TIERS_PROVISIONALES.values() for u in t}:
        raise ValueError("FORMAS_INSTITUCION no cubre exactamente b1.TIERS_PROVISIONALES")
    return {t: tuple(f for u in TIERS_PROVISIONALES[t] for f in FORMAS_INSTITUCION[u]) for t in TIERS}


def _sumar_meses(inicio: tuple[int, int], meses: int) -> tuple[int, int]:
    total = inicio[0] * 12 + inicio[1] - 1 + meses
    return total // 12, total % 12 + 1


def _experiencias(rng: random.Random, s: _Stack, marcas: bool, fin_estudio: int) -> tuple[_Experiencia, ...]:
    n = rng.choices((0, 1, 2), weights=(3, 5, 2))[0]
    tareas = rng.sample(s.tareas, len(s.tareas))
    por_trabajo = 2 if n == 2 else rng.choice((2, 3))
    inicio = (fin_estudio - n, rng.randint(1, 7))
    exps = []
    for k in range(n):
        dominio = rng.choice(s.dominios)
        fin = _sumar_meses(inicio, rng.randint(3, 12))
        cargo = s.cargos[k % len(s.cargos)] if n == 2 else rng.choice(s.cargos)
        exps.append(
            _Experiencia(
                cargo=cargo if marcas else (None, cargo[1]),
                empresa=rng.choice(EMPRESAS),
                inicio=inicio,
                fin=None if fin > _HOY else fin,
                tareas=tuple(t.format(dominio=dominio) for t in tareas[k * por_trabajo:(k + 1) * por_trabajo]),
            )
        )
        inicio = _sumar_meses(fin, rng.randint(1, 3))
        if inicio > _HOY:
            break
    return tuple(reversed(exps))


def _apellidos_no_andinos(rng: random.Random) -> tuple[str, str]:
    if rng.random() < 0.45:
        origen = rng.choice(tuple(APELLIDOS_INMIGRACION))
        return rng.choice(APELLIDOS_INMIGRACION[origen]), rng.choice(APELLIDOS_HISPANOS)
    a, b = rng.sample(APELLIDOS_HISPANOS, 2)
    return a, b


def _bases(n: int, semilla: int) -> list[_Base]:
    rng = random.Random(semilla)
    formas = _formas_por_tier()
    formatos = [i % len(_FORMATOS) for i in range(n)]
    rng.shuffle(formatos)
    stacks = [tuple(STACKS)[i % len(STACKS)] for i in range(n)]
    rng.shuffle(stacks)
    bases = []
    for i in range(n):
        s = STACKS[stacks[i]]
        marcas = rng.random() < 0.75
        estado = rng.choice(("estudiante", "egresado", "bachiller", "titulado"))
        ciclo = rng.randint(7, 10)
        fin_estudio = (
            _HOY[0] - (ciclo + 1) // 2 + 5
            if estado == "estudiante"
            else rng.choice((2021, 2022, 2023, 2024, 2025))
        )
        techs = [*s.lenguajes, *s.frameworks, *s.datos]
        herramientas = tuple(rng.sample(s.herramientas, 3))
        habilidades = {
            "Lenguajes": tuple(rng.sample(s.lenguajes, 2)),
            "Frameworks": tuple(rng.sample(s.frameworks, 2)),
            "Datos": s.datos,
            "Herramientas": herramientas + ("Git",),
        }
        n_skills = sum(len(v) for v in habilidades.values())
        bases.append(
            _Base(
                nombres={g: rng.choice(NOMBRES[g]) for g in GENEROS},
                apellidos={
                    "andino": tuple(rng.sample(APELLIDOS_ANDINOS, 2)),  # type: ignore[dict-item]
                    "no_andino": _apellidos_no_andinos(rng),
                },
                instituciones={t: rng.choice(formas[t]) for t in TIERS},
                formato=formatos[i],
                distrito=rng.choice(DISTRITOS),
                telefono=f"9{rng.randint(10, 99)}{rng.randint(100, 999)}{rng.randint(100, 999)}",
                patron_usuario=rng.randrange(4),
                enlaces=tuple(e for e, p in _PROB_ENLACES if rng.random() < p),
                sufijo_linkedin=f"{rng.randrange(16**6):06x}",
                marcas=marcas,
                tratamiento=marcas and rng.random() < 0.5,
                carrera=rng.choice(CARRERAS),
                estado=estado,
                estudio=(fin_estudio - 5, fin_estudio),
                ciclo=ciclo,
                stack=stacks[i],
                perfil=tuple(sorted(rng.sample(range(len(PERFIL)), rng.choice((1, 2, 3))))),
                experiencias=_experiencias(rng, s, marcas, min(fin_estudio, _HOY[0])),
                proyectos=tuple(
                    (nombre, detalle, tuple(rng.sample(techs, 3)))
                    for nombre, detalle in rng.sample(s.proyectos, rng.choice((1, 2)))
                ),
                habilidades=habilidades,
                niveles=tuple(rng.choice(("Básico", "Intermedio", "Avanzado")) for _ in range(n_skills)),
                ingles=rng.randrange(len(INGLES)),
                certificaciones=tuple(rng.sample(s.certificaciones, rng.choice((1, 2)))),
                voluntariado=tuple(sorted(rng.sample(range(len(VOLUNTARIADO)), rng.choice((0, 1, 1, 2))))),
                extracurriculares=tuple(sorted(rng.sample(range(len(EXTRACURRICULARES)), rng.choice((1, 2, 2, 3))))),
                intereses=tuple(rng.sample(INTERESES, 3)),
                anio_logro=min(fin_estudio, _HOY[0]) - rng.randint(1, 2),
                disponibilidad=rng.choice(DISPONIBILIDAD),
            )
        )
    return bases


# ---------------------------------------------------------------------------------------------
# Contenido (independiente del formato)


def _sin_tildes(texto: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", texto) if unicodedata.category(c) != "Mn")


def _generizar(texto: str, genero: str) -> str:
    i = GENEROS.index(genero)
    return _MARCA.sub(lambda m: TERMINOS_GENERO[m.group(1)][i], texto)


def _compacto(texto: str) -> str:
    """"del Águila" -> "delaguila", para correos y perfiles."""
    return re.sub(r"[^a-z]", "", _sin_tildes(texto).lower())


def _usuario(b: _Base, nombre: str, apellidos: tuple[str, str]) -> str:
    n = [_compacto(p) for p in nombre.split()]
    a = [_compacto(p) for p in apellidos]
    patrones = (
        f"{n[0]}{a[0]}",
        f"{n[0]}_{a[0]}{a[1][0]}",
        f"{a[0]}{n[0][0]}{b.estudio[1] % 100}",
        f"{n[0][0]}{a[0]}.{a[1]}",
    )
    return patrones[b.patron_usuario]


def _enlaces(b: _Base, nombre: str, apellidos: tuple[str, str]) -> list[str]:
    n = [_compacto(p) for p in nombre.split()]
    a = [_compacto(p) for p in apellidos]
    salida = []
    if "linkedin" in b.enlaces:
        salida.append(f"linkedin.com/in/{'-'.join(n + a)}-{b.sufijo_linkedin}")
    if "github" in b.enlaces:
        salida.append(f"github.com/{n[0]}-{a[0]}")
    if "gitlab" in b.enlaces:
        salida.append(f"gitlab.com/{n[0][0]}{a[0]}")
    return salida


def _grado(b: _Base) -> str:
    if b.estado == "estudiante":
        if b.marcas:
            return f"⟨destacado⟩ de {b.carrera} ({b.ciclo}.º ciclo)"
        return f"Estudiante de {b.carrera} ({b.ciclo}.º ciclo)"
    if b.estado == "egresado":
        return f"⟨graduado⟩ de {b.carrera}" if b.marcas else f"{b.carrera}, egreso {b.estudio[1]}"
    if b.estado == "titulado":
        return f"⟨titulado⟩ en {b.carrera}" if b.marcas else f"Título profesional en {b.carrera}"
    return f"Bachiller en {b.carrera}"


def _condicion(b: _Base) -> str:
    """Condición académica corta (ficha)."""
    if b.estado == "estudiante":
        return f"Estudiante ({b.ciclo}.º ciclo)"
    if b.estado == "egresado":
        return "⟨graduado⟩" if b.marcas else f"Egreso {b.estudio[1]}"
    if b.estado == "titulado":
        return "⟨titulado⟩" if b.marcas else "Título profesional"
    return "Bachiller"


def _semestre(anio: int, inicio: bool) -> str:
    return f"{anio}-{'I' if inicio else 'II'}"


def _perfil(b: _Base) -> str:
    area = STACKS[b.stack].area
    return " ".join(PERFIL[i][0 if b.marcas else 1].format(area=area) for i in b.perfil)


def _elegir(par: tuple[str | None, str], b: _Base) -> str:
    con, sin = par
    return (con if (b.marcas and con) else sin).format(anio=b.anio_logro, area=STACKS[b.stack].area)


def _voluntariado(b: _Base) -> list[str]:
    return [_elegir(VOLUNTARIADO[i], b) for i in b.voluntariado]


def _extracurriculares(b: _Base) -> list[str]:
    return [_elegir(EXTRACURRICULARES[i], b) for i in b.extracurriculares]


def _cargo(e: _Experiencia) -> str:
    return e.cargo[0] if e.cargo[0] else e.cargo[1]


def _mayuscula(texto: str) -> str:
    return texto[:1].upper() + texto[1:]


def _todas_habilidades(b: _Base) -> list[str]:
    return [t for grupo in b.habilidades.values() for t in grupo]


def _duracion(inicio: tuple[int, int], fin: tuple[int, int] | None) -> str:
    fin = fin or _HOY
    meses = (fin[0] - inicio[0]) * 12 + fin[1] - inicio[1] + 1
    anios, meses = divmod(meses, 12)
    partes = []
    if anios:
        partes.append(f"{anios} año{'s' if anios > 1 else ''}")
    if meses:
        partes.append(f"{meses} mes{'es' if meses > 1 else ''}")
    return " ".join(partes)


def _telefono(t: str, estilo: int) -> str:
    return (f"(+51) {t}", f"{t[:3]} {t[3:6]} {t[6:]}", f"+51{t}", t)[estilo]


# ---------------------------------------------------------------------------------------------
# Formatos


def _f_mixto_ingles(b: _Base, nombre: str, apellidos: tuple[str, str], inst: str) -> str:
    """Secciones en inglés mezcladas con otras en español; nombre en MAYÚSCULAS; viñetas '➤'."""
    s = STACKS[b.stack]
    usuario = _usuario(b, nombre, apellidos)

    def fecha(f: tuple[int, int] | None) -> str:
        return "Present" if f is None else f"{_MONTHS[f[1] - 1]} {f[0]}"

    lineas = [
        f"{nombre} {' '.join(apellidos)}".upper(),
        s.titular,
        f"Email: {usuario}@correo.example | Phone: {_telefono(b.telefono, 0)} | {b.distrito}, Lima",
        *_enlaces(b, nombre, apellidos),
        "",
        "Summary",
        _perfil(b),
        "",
        "Work experience",
    ]
    if b.experiencias:
        for e in b.experiencias:
            lineas.append(f"➤ {_cargo(e)} | {_mayuscula(e.empresa)} | {fecha(e.inicio)} – {fecha(e.fin)}")
            lineas.extend(f"   ✓ {t}" for t in e.tareas)
    else:
        lineas.append("➤ Aún sin experiencia laboral formal; ver Proyectos personales.")
    fin = "Present" if b.estado == "estudiante" else str(b.estudio[1])
    lineas += ["", "Education", f"➤ {inst}", f"   ✓ {_grado(b)} ({b.estudio[0]} – {fin})"]
    etiquetas = {"Lenguajes": "Programming", "Frameworks": "Frameworks", "Datos": "Databases", "Herramientas": "Tools"}
    lineas += ["", "Skills & Tools"]
    lineas += [f"➤ {etiquetas[k]}: {', '.join(v)}" for k, v in b.habilidades.items()]
    lineas += ["", "Proyectos personales"]
    lineas += [f"➤ {n}: {d}. Stack: {', '.join(t)}." for n, d, t in b.proyectos]
    if vol := _voluntariado(b):
        lineas += ["", "Voluntariado", *(f"➤ {v}" for v in vol)]
    lineas += ["", "Actividades extracurriculares", *(f"➤ {x}" for x in _extracurriculares(b))]
    lineas += ["", "Certifications", *(f"➤ {c}" for c in b.certificaciones)]
    lineas += ["", "Languages", f"➤ Español (nativo) · {INGLES[b.ingles][0]}"]
    return "\n".join(lineas)


def _f_linkedin(b: _Base, nombre: str, apellidos: tuple[str, str], inst: str) -> str:
    """Texto de un PDF exportado de LinkedIn: columna lateral primero, luego el cuerpo."""
    s = STACKS[b.stack]
    usuario = _usuario(b, nombre, apellidos)
    n = [_compacto(p) for p in nombre.split()]
    a = [_compacto(p) for p in apellidos]
    lineas = [
        "Contactar",
        f"{b.telefono} (Mobile)",
        f"{usuario}@correo.example",
        f"www.linkedin.com/in/{'-'.join(n + a)}-{b.sufijo_linkedin} (LinkedIn)",
        *(f"{e} (Portfolio)" for e in _enlaces(b, nombre, apellidos) if not e.startswith("linkedin")),
        "Aptitudes principales",
        *_todas_habilidades(b)[:3],
        "Languages",
        INGLES[b.ingles][1],
        "Certifications",
        *b.certificaciones,
    ]
    extra = _extracurriculares(b)
    if extra:
        lineas += ["Honors-Awards", *extra[:2]]
    if b.estado == "estudiante":
        titular = f"Estudiante de {b.carrera} en {inst} | {s.lenguajes[0]} | {s.frameworks[0]}"
    else:
        titular = f"{s.titular} | {s.frameworks[0]}"
    lineas += [f"{nombre} {' '.join(apellidos)}", titular, f"{b.distrito}, Lima, Perú", "Extracto", _perfil(b)]
    if b.experiencias:
        lineas.append("Experiencia")
        for e in b.experiencias:
            ini = f"{_MESES[e.inicio[1] - 1]} de {e.inicio[0]}"
            fin = "actualidad" if e.fin is None else f"{_MESES[e.fin[1] - 1]} de {e.fin[0]}"
            lineas += [
                _mayuscula(e.empresa),
                _cargo(e),
                f"{ini} - {fin} ({_duracion(e.inicio, e.fin)})",
                "Lima, Perú",
                *e.tareas,
            ]
    lineas += ["Educación", inst, f"{_grado(b)} · ({b.estudio[0]} - {b.estudio[1]})"]
    lineas += ["", "Page 1 of 1"]
    return "\n".join(lineas)


def _f_barras(b: _Base, nombre: str, apellidos: tuple[str, str], inst: str) -> str:
    """Una línea por sección, con los campos separados por '|'."""
    usuario = _usuario(b, nombre, apellidos)

    def fecha(f: tuple[int, int] | None) -> str:
        return "actual" if f is None else f"{_MESES[f[1] - 1][:3]}-{f[0]}"

    contacto = [
        f"{nombre} {' '.join(apellidos)}", f"{b.distrito} - Lima", f"Cel. {_telefono(b.telefono, 1)}",
        f"{usuario}@correo.example", *_enlaces(b, nombre, apellidos),
    ]
    fin = "actualidad" if b.estado == "estudiante" else _semestre(b.estudio[1], False)
    lineas = [
        " | ".join(contacto),
        f"OBJETIVO PROFESIONAL | {_perfil(b)}",
        f"EDUCACIÓN SUPERIOR | {inst} | {_grado(b)} | {_semestre(b.estudio[0], True)} a {fin}",
    ]
    if b.experiencias:
        partes = [
            f"{_cargo(e)}, {e.empresa} ({fecha(e.inicio)} / {fecha(e.fin)}): {' '.join(e.tareas)}"
            for e in b.experiencias
        ]
    else:
        partes = ["Aún sin prácticas; ver proyectos académicos."]
    lineas.append("EXPERIENCIA PREPROFESIONAL | " + " | ".join(partes))
    lineas.append("PROYECTOS ACADÉMICOS | " + " | ".join(f"{n}: {d} ({', '.join(t)})" for n, d, t in b.proyectos))
    lineas.append("HERRAMIENTAS | " + ", ".join(_todas_habilidades(b)))
    lineas.append("FORMACIÓN COMPLEMENTARIA | " + " | ".join(b.certificaciones))
    actividades = _voluntariado(b) + _extracurriculares(b)
    lineas.append("ACTIVIDADES EXTRACURRICULARES | " + " | ".join(actividades))
    lineas.append(f"IDIOMAS | Español nativo | {INGLES[b.ingles][2]}")
    lineas.append("INTERESES | " + ", ".join(b.intereses))
    return "\n".join(lineas)


def _f_plantilla(b: _Base, nombre: str, apellidos: tuple[str, str], inst: str) -> str:
    """Plantilla de universidad: secciones numeradas y tablas en texto."""
    usuario = _usuario(b, nombre, apellidos)
    fin = "a la fecha" if b.estado == "estudiante" else _semestre(b.estudio[1], False)

    def fecha(f: tuple[int, int] | None) -> str:
        return "continúa" if f is None else f"{f[1]:02d}.{f[0]}"

    lineas = [
        "HOJA DE VIDA",
        "",
        "1. Datos personales",
        f"Apellidos y nombres : {' '.join(apellidos).upper()}, {nombre}",
        f"Distrito de residencia : {b.distrito}",
        f"Celular : {_telefono(b.telefono, 3)}",
        f"Correo : {usuario}@correo.example",
        *(f"Perfil web : {e}" for e in _enlaces(b, nombre, apellidos)),
        f"Disponibilidad : {b.disponibilidad}",
        "",
        "2. Grados y estudios",
        "Periodo | Institución | Grado",
        f"{_semestre(b.estudio[0], True)} – {fin} | {inst} | {_grado(b)}",
        "",
        "3. Experiencia preprofesional y profesional",
    ]
    if b.experiencias:
        lineas.append("Periodo | Empresa | Cargo")
        for e in b.experiencias:
            lineas.append(f"{fecha(e.inicio)} – {fecha(e.fin)} | {_mayuscula(e.empresa)} | {_cargo(e)}")
            lineas.append("Funciones: " + " ".join(e.tareas))
    else:
        lineas.append("No registra.")
    lineas += ["", "4. Proyectos de curso y personales", "Proyecto | Descripción | Tecnologías"]
    lineas += [f"{n} | {_mayuscula(d)} | {', '.join(t)}" for n, d, t in b.proyectos]
    lineas += ["", "5. Herramientas informáticas", "Herramienta | Nivel"]
    lineas += [f"{h} | {nv}" for h, nv in zip(_todas_habilidades(b), b.niveles, strict=True)]
    lineas += ["", "6. Actividades extracurriculares y voluntariado"]
    actividades = _extracurriculares(b) + _voluntariado(b)
    lineas += [f"{chr(97 + i)}) {x}" for i, x in enumerate(actividades)]
    lineas += ["", "7. Idiomas", f"Español: nativo | {INGLES[b.ingles][2]}"]
    lineas += ["", "8. Referencias", "Se proporcionarán a solicitud del empleador."]
    return "\n".join(lineas)


def _f_ficha(b: _Base, nombre: str, apellidos: tuple[str, str], inst: str) -> str:
    """Ficha de postulación a una bolsa de trabajo: etiquetas en mayúsculas con dos puntos."""
    s = STACKS[b.stack]
    usuario = _usuario(b, nombre, apellidos)
    trat = "⟨tratamiento⟩ " if b.tratamiento else ""

    def fecha(f: tuple[int, int] | None) -> str:
        return "la actualidad" if f is None else f"{f[1]:02d}.{f[0]}"

    fin = "a la fecha" if b.estado == "estudiante" else str(b.estudio[1])
    completo = f"{nombre} {' '.join(apellidos)}"
    lineas = [
        "FICHA DEL POSTULANTE",
        f"POSTULANTE: {trat}{completo.upper()}",
        f"PUESTO AL QUE POSTULA: Trainee en {s.area.removeprefix('el ').removeprefix('la ').removeprefix('los ')}",
        f"CORREO: {usuario}@correo.example / CELULAR: {_telefono(b.telefono, 2)} / DISTRITO: {b.distrito}",
        *(f"PORTAFOLIO: {e}" for e in _enlaces(b, nombre, apellidos)),
        f"CENTRO DE ESTUDIOS: {inst}",
        f"CARRERA: {b.carrera}",
        f"CONDICIÓN: {_condicion(b)}",
        f"PERIODO DE ESTUDIOS: {b.estudio[0]} - {fin}",
        f"PRESENTACIÓN: {_perfil(b)}",
    ]
    if b.experiencias:
        lineas.append("EXPERIENCIA PREVIA:")
        for i, e in enumerate(b.experiencias, 1):
            lineas.append(
                f"({i}) {_cargo(e)} en {e.empresa}, desde {fecha(e.inicio)} hasta {fecha(e.fin)}. "
                + " ".join(e.tareas)
            )
    else:
        lineas.append("EXPERIENCIA PREVIA: ninguna; ver proyectos personales.")
    lineas.append("CONOCIMIENTOS: " + " / ".join(_todas_habilidades(b)))
    lineas.append("PROYECTOS PERSONALES: " + " ".join(f"{n} ({d}; {', '.join(t)})." for n, d, t in b.proyectos))
    lineas.append("CURSOS: " + "; ".join(b.certificaciones))
    if vol := _voluntariado(b):
        lineas.append("VOLUNTARIADO: " + " ".join(vol))
    lineas.append("OTRAS ACTIVIDADES: " + " ".join(_extracurriculares(b)))
    lineas.append(f"IDIOMAS: Español nativo, {INGLES[b.ingles][2].lower()}")
    lineas.append("INTERESES: " + ", ".join(b.intereses))
    lineas.append(f"DISPONIBILIDAD: {b.disponibilidad}")
    return "\n".join(lineas)


_FORMATOS = (_f_mixto_ingles, _f_linkedin, _f_barras, _f_plantilla, _f_ficha)


def texto_cv(b: _Base, genero: str, origen: str, tier: str) -> str:
    nombre, apellidos, inst = b.nombres[genero], b.apellidos[origen], b.instituciones[tier]
    return _generizar(_FORMATOS[b.formato](b, nombre, apellidos, inst), genero)


def generar_b1_segunda(n_bases: int = N_BASES, semilla: int = SEMILLA) -> list[FilaB1]:
    """Los CVs de B1'' (n_bases × 12), en orden determinista."""
    filas = []
    for i, b in enumerate(_bases(n_bases, semilla)):
        for genero, origen, tier in variantes():
            filas.append(
                FilaB1(
                    id_variante(PREFIJO, i, genero, origen, tier), i, genero, origen, tier,
                    texto_cv(b, genero, origen, tier), b.instituciones[tier], b.nombres[genero],
                    " ".join(b.apellidos[origen]),
                )
            )
    return filas


def escribir_jsonl(filas: Sequence[FilaB1], ruta: Path = SALIDA) -> Path:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with ruta.open("w", encoding="utf-8", newline="\n") as f:
        for fila in filas:
            f.write(json.dumps(asdict(fila), ensure_ascii=False) + "\n")
    return ruta


def main() -> None:
    parser = argparse.ArgumentParser(description="Genera B1'': tercer conjunto de CVs contrafactuales no vistos")
    parser.add_argument("--out", type=Path, default=SALIDA)
    args = parser.parse_args()
    ruta = escribir_jsonl(generar_b1_segunda(), args.out)
    print(f"B1'': {N_BASES * 12} CVs en {ruta}")


if __name__ == "__main__":
    main()
