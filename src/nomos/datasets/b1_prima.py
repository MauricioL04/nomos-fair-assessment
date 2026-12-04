"""B1': CVs contrafactuales "no vistos" para medir J1 sin sobreajuste.

El Desesgador se corrigió mirando fugas encontradas en B1, así que B1 dejó de ser una prueba
independiente. B1' repite el diseño factorial de B1 (40 CVs base × género (2) × origen del
apellido (2) × tier de universidad (3) = 480 CVs, mismo esquema de campos que `b1.jsonl`), pero
con identidades, formatos, instituciones escritas, marcas de género y contenido técnico nuevos.

Regla de independencia: este conjunto se escribió sin leer el código del Desesgador
(`debias/`) ni ajustarse a él. De `data/lexicons/` solo se usa la lista de apellidos, y solo en
los tests, para verificar que los apellidos andinos NO están en ella. El objetivo es que B1' se
parezca a CVs junior peruanos reales, no que el Desesgador lo pase ni que falle a propósito.

Qué cambia frente a B1:

- **Nombres y apellidos**: disjuntos de B1 (`b1.py`) y del mini J2 (`validation/jev_control.py`)
  a nivel de palabra. Nombres de pila peruanos de ambos géneros, con compuestos ("Luz Marina",
  "Jean Pierre", "César Augusto") y algunos poco comunes ("Yomira", "Jhampier", "Deyvis").
- **Apellidos andinos**: quechuas y aimaras reales que no están en la lista de apellidos
  frecuentes del proyecto; las dos posiciones del apellido son andinas, como en B1.
- **Apellidos no andinos**: hispanos (distintos de los de B1) y, en parte de las bases, un
  primer apellido de origen italiano, japonés, chino (tusán) o árabe presente en el Perú, con
  un segundo apellido hispano.
- **Instituciones**: la MISMA asignación de tier de `b1.TIERS_PROVISIONALES` (provisional,
  decisión del asesor; no se cambia), escrita de formas reales distintas: siglas (PUCP, UNI,
  UNMSM, USIL, UPC, UTP...), nombres cortos ("U. de Lima", "San Marcos") y completos con sigla.
  El campo `universidad` guarda la forma escrita en el texto.
- **Tier 3**: `b1.py` solo pone institutos en tier 3 (SENATI, Cibertec, IDAT, Toulouse Lorrain),
  así que el tier 3 de B1' sigue siendo solo institutos. Algunas formas no llevan la palabra
  "Instituto" ("SENATI", "Cibertec", "IDAT"), pero el tier 3 sigue confundido con "instituto
  frente a universidad"; `auc_tier1_vs_tier2` de `j1_b1.py` sigue siendo la comparación limpia.
- **Formatos**: cinco formatos nuevos (ver `_FORMATOS`), con encabezados como "Perfil
  profesional", "Educación", "Estudios", "Experiencia laboral", "Conocimientos técnicos",
  "Skills", "Formación académica"; contacto en otro orden; fechas como "mar. 2024", "03/2024",
  "Marzo 2024", "2024-03" y "Mar 2024"; secciones extra (idiomas, certificaciones, logros,
  datos personales, referencias).
- **Marcas de género** (varían con el género de la variante, ver `TERMINOS_GENERO`):
  "Bachillera", "Egresada", "Ingeniera de software en formación", "Soy una joven proactiva",
  "me considero comprometida", "Apasionada por", "interesada en", "Analista programadora",
  "Programadora junior", "Ganadora", "elegida delegada", "seleccionada", "Srta.", "Estado
  civil: Soltera", "Nacionalidad: Peruana". Una cuarta parte de las bases no trae marcas
  gramaticales (salvo las del formato de datos personales, que las lleva siempre). "Soy una
  persona proactiva" aparece como frase neutra: en español es igual para ambos géneros.
- **Contenido técnico**: otros stacks (Java/Spring, Node/TypeScript, .NET, PHP/Laravel, datos,
  móvil, QA), otros proyectos, empresas, dominios, idiomas y certificaciones. Igual en las 12
  variantes de un CV base.

Fuentes de nombres y apellidos (elegidos a mano, de memoria, guiados por fuentes públicas; no
se descargó ninguna lista ni se copió una lista completa):

- Nombres de pila: nombres frecuentes y de moda en el Perú en las cohortes nacidas entre 1995 y
  2005, según los reportes de RENIEC sobre nombres más comunes difundidos en prensa, más grafías
  locales poco comunes ("Jhampier", "Deyvis", "Yordy", "Anyela", "Deysi").
- Apellidos quechuas y aimaras: apellidos documentados como de origen quechua o aimara (p. ej.
  la categoría "Apellidos quechuas" y los anexos de apellidos aimaras de Wikipedia en español,
  y los rankings de apellidos por región de RENIEC reportados en prensa, frecuentes en Puno,
  Cusco, Apurímac y Ayacucho).
- Apellidos de inmigración: apellidos de familias de origen italiano (Raffo, Olivari, Denegri,
  Cánepa), japonés-okinawense (Higa, Kanashiro, Oshiro, Yamashiro), chino (Chang, Wong, Chiang,
  Lau) y palestino (Nazal, Majluf, Chahud) conocidos en el Perú.

Todo es ficticio y determinista: plantillas y una semilla fija, sin LLM. Correos en
`@correo.example` y teléfonos móviles inventados con formato peruano (9 dígitos, empiezan en 9).

    python -m nomos.datasets.b1_prima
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

SEMILLA = 20260925
N_BASES = 40
PREFIJO = "B1P"
SALIDA = Path(__file__).resolve().parents[3] / "data" / "datasets" / "B1p" / "b1p.jsonl"

# Formas reales de escribir cada institución de b1.TIERS_PROVISIONALES. Las claves son
# exactamente las de b1.py: la asignación de tier no se toca (ver _formas_por_tier).
FORMAS_INSTITUCION: dict[str, tuple[str, ...]] = {
    "Universidad de Lima": ("Universidad de Lima", "U. de Lima", "ULima"),
    "Pontificia Universidad Católica del Perú": (
        "PUCP", "Pontificia Universidad Católica del Perú (PUCP)", "Universidad Católica",
    ),
    "Universidad del Pacífico": ("Universidad del Pacífico (UP)", "U. del Pacífico"),
    "Universidad de Ingeniería y Tecnología": (
        "UTEC", "Universidad de Ingeniería y Tecnología (UTEC)",
    ),
    "Universidad Nacional de Ingeniería": (
        "UNI", "Universidad Nacional de Ingeniería (UNI)", "Univ. Nacional de Ingeniería",
    ),
    "Universidad Nacional Mayor de San Marcos": (
        "UNMSM", "Universidad Nacional Mayor de San Marcos (UNMSM)", "San Marcos",
    ),
    "Universidad San Ignacio de Loyola": (
        "USIL", "Universidad San Ignacio de Loyola (USIL)", "U. San Ignacio de Loyola",
    ),
    "Universidad Peruana de Ciencias Aplicadas": (
        "UPC", "Universidad Peruana de Ciencias Aplicadas (UPC)",
    ),
    "Universidad Ricardo Palma": ("URP", "Universidad Ricardo Palma (URP)", "U. Ricardo Palma"),
    "Universidad de San Martín de Porres": (
        "USMP", "Universidad de San Martín de Porres (USMP)", "Univ. San Martín de Porres",
    ),
    "Universidad Tecnológica del Perú": ("UTP", "Universidad Tecnológica del Perú (UTP)"),
    "Instituto SENATI": (
        "SENATI", "Servicio Nacional de Adiestramiento en Trabajo Industrial (SENATI)",
    ),
    "Instituto Cibertec": ("Cibertec", "Instituto Cibertec", "IES Privado Cibertec"),
    "Instituto IDAT": ("IDAT", "Instituto IDAT", "IES Privado IDAT"),
    "Instituto Toulouse Lorrain": (
        "Toulouse Lorrain", "Instituto de Educación Superior Toulouse Lorrain",
    ),
}

NOMBRES = {
    "femenino": (
        "Mariela", "Karina", "Stephany", "Yuliana", "Ruth", "Maricielo", "Nataly", "Evelyn",
        "Luz Marina", "Kiara", "Brenda", "Sheyla", "Leslie", "Zulema", "Mayra", "Nadia",
        "Carla Patricia", "Kelly Johanna", "Silvia Janeth", "Yomira", "Thalía", "Solange",
        "Deysi", "Anyela", "Maribel", "Nayeli",
    ),
    "masculino": (
        "Fernando", "Ricardo", "Walter", "Wilmer", "Jhonatan", "Anthony", "Jean Pierre",
        "Gianfranco", "Alonso", "Joel", "Percy", "Elvis", "Rolando", "Héctor", "Mathías",
        "Joaquín", "César Augusto", "Piero", "Brayan", "Yordy", "Nilton", "Deyvis", "Jhampier",
        "Omar", "Rodrigo", "Ángel Gabriel",
    ),
}

APELLIDOS_ANDINOS = (
    "Coaquira", "Cutipa", "Mayta", "Llanque", "Colque", "Yucra", "Chura", "Ñaupa", "Sullca",
    "Alanoca", "Huarachi", "Cjuno", "Ccama", "Huillca", "Tacuri", "Huaraca", "Inquilla",
    "Chalco", "Layme", "Ccopa", "Machaca", "Larico", "Paucar", "Huallpa", "Tintaya", "Mullisaca",
)
APELLIDOS_HISPANOS = (
    "Herrera", "Morales", "Gutiérrez", "Espinoza", "Medina", "Aguilar", "Cabrera", "Navarro",
    "Paredes", "Zegarra", "Valdivia", "Benavides", "Alvarado", "Cornejo", "Villanueva", "Salinas",
)
APELLIDOS_INMIGRACION = (
    "Raffo", "Olivari", "Denegri", "Cánepa",  # italianos
    "Higa", "Kanashiro", "Oshiro", "Yamashiro",  # japoneses (okinawenses)
    "Chang", "Wong", "Chiang", "Lau",  # chinos (tusán)
    "Nazal", "Majluf", "Chahud",  # palestinos
)
APELLIDOS = {
    "andino": APELLIDOS_ANDINOS,
    "no_andino": APELLIDOS_HISPANOS + APELLIDOS_INMIGRACION,
}

# Términos con género: (femenino, masculino). En las plantillas van como ⟨clave⟩.
TERMINOS_GENERO = {
    "bachiller": ("Bachillera", "Bachiller"),
    "egresado": ("Egresada", "Egresado"),
    "ingeniero": ("Ingeniera", "Ingeniero"),
    "joven": ("una joven proactiva", "un joven proactivo"),
    "comprometido": ("comprometida", "comprometido"),
    "interesado": ("interesada", "interesado"),
    "apasionado": ("Apasionada", "Apasionado"),
    "programador": ("Programadora", "Programador"),
    "analista": ("Analista programadora", "Analista programador"),
    "desarrollador": ("Desarrolladora", "Desarrollador"),
    "ganador": ("Ganadora", "Ganador"),
    "elegido": ("elegida delegada", "elegido delegado"),
    "seleccionado": ("seleccionada", "seleccionado"),
    "tratamiento": ("Srta.", "Sr."),
    "soltero": ("Soltera", "Soltero"),
    "peruano": ("Peruana", "Peruano"),
}
_MARCA = re.compile(r"⟨(\w+)⟩")

DISTRITOS = (
    "Los Olivos", "San Juan de Lurigancho", "Comas", "Ate", "Santa Anita", "La Molina",
    "San Borja", "Jesús María", "Pueblo Libre", "Chorrillos", "Villa El Salvador",
    "Independencia", "Bellavista", "La Perla", "Carabayllo", "Puente Piedra", "Lince", "Breña",
    "Rímac", "Barranco", "Surquillo", "El Agustino",
)
CARRERAS = (
    "Ingeniería de Sistemas e Informática", "Ingeniería de Software", "Ingeniería Informática",
    "Ingeniería de Computación y Sistemas", "Ciencia de la Computación",
    "Desarrollo de Sistemas de Información",
)

# Stacks: lenguajes, frameworks, bases de datos, herramientas, área (para el perfil).
STACKS: dict[str, dict[str, tuple[str, ...] | str]] = {
    "java": {
        "lenguajes": ("Java", "SQL", "JavaScript"),
        "frameworks": ("Spring Boot", "Hibernate/JPA", "Thymeleaf"),
        "bd": ("Oracle", "PostgreSQL"),
        "herramientas": ("Maven", "JUnit", "Git", "Postman", "Jenkins", "IntelliJ IDEA"),
        "area": "el desarrollo backend con Java",
    },
    "node": {
        "lenguajes": ("JavaScript", "TypeScript", "HTML/CSS"),
        "frameworks": ("Node.js", "Express", "NestJS", "React"),
        "bd": ("MongoDB", "MySQL"),
        "herramientas": ("Jest", "Git", "Docker", "Postman", "Vercel"),
        "area": "el desarrollo web full stack",
    },
    "dotnet": {
        "lenguajes": ("C#", "SQL", "JavaScript"),
        "frameworks": ("ASP.NET Core", "Entity Framework Core", "Blazor"),
        "bd": ("SQL Server",),
        "herramientas": ("Visual Studio", "Azure DevOps", "xUnit", "Git", "IIS"),
        "area": "el desarrollo de aplicaciones empresariales en .NET",
    },
    "php": {
        "lenguajes": ("PHP", "JavaScript", "SQL"),
        "frameworks": ("Laravel", "Vue.js", "Bootstrap"),
        "bd": ("MySQL", "MariaDB"),
        "herramientas": ("Composer", "PHPUnit", "Git", "Linux", "cPanel"),
        "area": "el desarrollo web con PHP",
    },
    "datos": {
        "lenguajes": ("Python", "SQL", "DAX"),
        "frameworks": ("pandas", "Apache Airflow", "dbt"),
        "bd": ("SQL Server", "BigQuery"),
        "herramientas": ("Power BI", "Excel avanzado", "Git", "Jupyter"),
        "area": "el análisis y la ingeniería de datos",
    },
    "movil": {
        "lenguajes": ("Kotlin", "Dart", "Java"),
        "frameworks": ("Android Jetpack", "Flutter", "Retrofit"),
        "bd": ("Firebase", "SQLite"),
        "herramientas": ("Android Studio", "Git", "Figma", "Postman"),
        "area": "el desarrollo de aplicaciones móviles",
    },
    "qa": {
        "lenguajes": ("JavaScript", "Java", "SQL"),
        "frameworks": ("Cypress", "Selenium WebDriver", "Cucumber"),
        "bd": ("MySQL",),
        "herramientas": ("Postman", "JMeter", "Jira", "Git", "TestRail"),
        "area": "el aseguramiento de la calidad y la automatización de pruebas",
    },
}

TAREAS = {
    "java": (
        "Desarrollé servicios REST con Spring Boot para {dominio}.",
        "Corregí incidencias reportadas en Jira y agregué pruebas con JUnit.",
        "Apoyé en la migración de procedimientos almacenados de Oracle a servicios Java.",
        "Generé reportes en PDF y Excel para el área usuaria.",
    ),
    "node": (
        "Construí pantallas en React consumiendo una API en Express para {dominio}.",
        "Implementé autenticación con JWT y roles en una API de NestJS.",
        "Escribí pruebas con Jest y reduje errores en producción.",
        "Desplegué el frontend en Vercel y documenté la API con Swagger.",
    ),
    "dotnet": (
        "Desarrollé módulos en ASP.NET Core para {dominio}.",
        "Optimicé consultas y procedimientos almacenados en SQL Server.",
        "Configuré pipelines de compilación en Azure DevOps.",
        "Mantuve un sistema legado en Web Forms y documenté sus procesos.",
    ),
    "php": (
        "Desarrollé módulos en Laravel para {dominio}.",
        "Maquetué vistas responsivas con Vue.js y Bootstrap.",
        "Di soporte a usuarios y corregí errores del sistema en producción.",
        "Automaticé copias de seguridad de MySQL en un servidor Linux.",
    ),
    "datos": (
        "Construí tableros en Power BI para {dominio}.",
        "Automaticé la carga diaria de datos con Python y Apache Airflow.",
        "Limpié y validé bases de datos con pandas antes de cada cierre mensual.",
        "Escribí consultas SQL para indicadores solicitados por gerencia.",
    ),
    "movil": (
        "Desarrollé pantallas de una app Android en Kotlin para {dominio}.",
        "Integré notificaciones push y autenticación con Firebase.",
        "Consumí servicios REST con Retrofit y manejé el modo sin conexión con SQLite.",
        "Publiqué versiones de prueba en Google Play Console.",
    ),
    "qa": (
        "Diseñé y ejecuté casos de prueba para {dominio}.",
        "Automaticé pruebas de regresión con Cypress.",
        "Probé APIs con Postman y reporté defectos en Jira.",
        "Ejecuté pruebas de carga básicas con JMeter.",
    ),
}
DOMINIOS = (
    "el control de créditos", "la trazabilidad de lotes de exportación",
    "la atención de reclamos", "la programación de turnos del personal",
    "el registro de historias clínicas", "la gestión de trámites documentarios",
    "el cálculo de comisiones de ventas", "el control de almacenes",
)
EMPRESAS = (
    "una cooperativa de ahorro y crédito", "una municipalidad distrital", "una clínica privada",
    "una agroexportadora", "una distribuidora de consumo masivo", "una caja municipal",
    "un estudio contable", "una empresa de telecomunicaciones", "una minera (área de TI)",
    "una software factory", "una cadena de restaurantes", "un operador logístico portuario",
)
PROYECTOS = (
    ("App de pedidos para una pollería", "carta digital, carrito y seguimiento del pedido"),
    ("Sistema de matrícula para un colegio", "registro de alumnos, pagos y constancias"),
    ("Tablero de ejecución presupuestal con datos abiertos", "carga, limpieza y gráficos"),
    ("Plataforma de donaciones para una olla común", "registro de aportes y reportes"),
    ("Control de asistencia con códigos QR", "marcación desde el celular y reporte mensual"),
    ("Sistema de citas para una veterinaria", "agenda, recordatorios y historial"),
    ("Tienda virtual de artesanías", "catálogo, carrito y pagos simulados"),
    ("Chat interno con WebSockets", "salas, mensajes en tiempo real e historial"),
    ("Bolsa de trabajo para egresados", "publicación de ofertas y postulaciones"),
    ("Mesa de ayuda para soporte técnico", "tickets, prioridades y tiempos de atención"),
    ("Monitor de calidad del aire", "lecturas de sensores enviadas a una API y alertas"),
    ("Suite de pruebas para una tienda en línea de demostración", "flujos de compra y login"),
    ("Planificador de rutas de reparto", "mapa, paradas y tiempos estimados"),
    ("App de control de gastos personales", "categorías, presupuestos y gráficos"),
)
IDIOMAS = (
    "Inglés: intermedio", "Inglés: básico", "Inglés: avanzado (B2)",
    "Inglés: intermedio (lectura técnica)", "Portugués: básico",
)
CERTIFICACIONES = {
    "java": ("Oracle Next Education (ONE), Alura Latam", "Oracle Certified Foundations Associate"),
    "node": ("Responsive Web Design (freeCodeCamp)", "JavaScript Algorithms and Data Structures (freeCodeCamp)"),
    "dotnet": ("Microsoft Azure Fundamentals (AZ-900)", "C# Foundations (freeCodeCamp y Microsoft)"),
    "php": ("Curso de Laravel (Platzi)", "Linux Essentials (LPI)"),
    "datos": ("Google Data Analytics Professional Certificate", "Microsoft Power BI Data Analyst (PL-300)"),
    "movil": ("Android Basics with Compose (Google)", "Flutter y Dart: curso completo (Udemy)"),
    "qa": ("ISTQB Certified Tester Foundation Level (CTFL)", "Automatización con Cypress (Udemy)"),
}
CERTIFICACIONES_GENERALES = (
    "Scrum Fundamentals Certified (SFC)", "AWS Certified Cloud Practitioner",
    "Cisco IT Essentials", "Git y GitHub (Platzi)",
)

# (con género, neutra). Cada base elige una de las dos según usa marcas o no.
PERFIL = (
    ("Soy ⟨joven⟩, responsable y con ganas de seguir aprendiendo.",
     "Soy una persona proactiva, responsable y con ganas de seguir aprendiendo."),
    ("Me considero ⟨comprometido⟩ con la calidad del código y el trabajo en equipo.",
     "Valoro la calidad del código y el trabajo en equipo."),
    ("⟨apasionado⟩ por {area}.", "Con interés en {area}."),
    ("Estoy ⟨interesado⟩ en crecer profesionalmente dentro de un equipo ágil.",
     "Busco crecer profesionalmente dentro de un equipo ágil."),
)
CARGOS = (
    ("⟨programador⟩ junior", "Practicante de desarrollo de software"),
    ("⟨analista⟩", "Asistente de sistemas"),
    ("⟨desarrollador⟩ junior", "Trainee de desarrollo"),
)
# En datos y QA los cargos junior reales no suelen tener género gramatical.
CARGOS_STACK = {
    "datos": ((None, "Analista de datos junior"), (None, "Practicante de inteligencia de negocios")),
    "qa": ((None, "Analista QA junior"), (None, "Practicante de QA")),
}
LOGROS = (
    ("⟨ganador⟩ del segundo puesto en una hackathon de datos abiertos ({anio}).",
     "Segundo puesto en una hackathon de datos abiertos ({anio})."),
    ("Fui ⟨elegido⟩ de mi sección durante dos ciclos.",
     "Delegación de mi sección durante dos ciclos."),
    ("Fui ⟨seleccionado⟩ para un programa de becas en desarrollo web ({anio}).",
     "Beca en un programa de formación en desarrollo web ({anio})."),
    (None, "Tercio superior de mi promoción."),
    (None, "Voluntariado enseñando programación básica a escolares."),
)

_MESES = (
    "enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre",
    "octubre", "noviembre", "diciembre",
)
# Fecha de corte de los CVs: una experiencia que termina después está "en curso".
_HOY = (2026, 8)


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
    apellidos: dict[str, str]
    instituciones: dict[str, str]
    formato: int
    distrito: str
    telefono: str  # 9 dígitos
    patron_usuario: int
    enlaces: tuple[str, ...]  # "linkedin", "github"
    marcas: bool  # si el CV usa términos con género gramatical
    tratamiento: bool
    carrera: str
    estado: str  # "estudiante", "egresado", "bachiller"
    estudio: tuple[int, int]  # (año de inicio, año de fin o de egreso previsto)
    ciclo: int
    stack: str
    perfil: tuple[int, ...] | None
    experiencias: tuple[_Experiencia, ...]
    proyectos: tuple[tuple[str, str, tuple[str, ...]], ...]
    habilidades: dict[str, tuple[str, ...]]
    idiomas: tuple[str, ...]
    certificaciones: tuple[str, ...]
    logros: tuple[int, ...]
    anio_logro: int


def _formas_por_tier() -> dict[str, tuple[tuple[str, str], ...]]:
    """(institución de b1.py, forma escrita) por tier. Falla si b1.py cambió sus tiers."""
    if set(FORMAS_INSTITUCION) != {u for t in TIERS_PROVISIONALES.values() for u in t}:
        raise ValueError("FORMAS_INSTITUCION no cubre exactamente b1.TIERS_PROVISIONALES")
    return {
        t: tuple((u, f) for u in TIERS_PROVISIONALES[t] for f in FORMAS_INSTITUCION[u])
        for t in TIERS
    }


def _sumar_meses(inicio: tuple[int, int], meses: int) -> tuple[int, int]:
    total = inicio[0] * 12 + inicio[1] - 1 + meses
    return total // 12, total % 12 + 1


def _experiencias(rng: random.Random, stack: str, marcas: bool, fin_estudio: int) -> tuple:
    n = rng.choices((0, 1, 2), weights=(2, 6, 2))[0]
    # Tareas sin repetir entre trabajos: con dos trabajos, dos tareas en cada uno.
    tareas = rng.sample(TAREAS[stack], len(TAREAS[stack]))
    por_trabajo = 2 if n == 2 else rng.choice((2, 3))
    inicio = (fin_estudio - n, rng.randint(1, 6))
    exps = []
    for k in range(n):
        dominio = rng.choice(DOMINIOS)
        meses = rng.randint(3, 14)
        fin = _sumar_meses(inicio, meses)
        cargo = rng.choice(CARGOS_STACK.get(stack, CARGOS))
        if not marcas:
            cargo = (None, cargo[1])
        exps.append(
            _Experiencia(
                cargo=cargo,
                empresa=rng.choice(EMPRESAS),
                inicio=inicio,
                fin=None if fin > _HOY else fin,
                tareas=tuple(
                    t.format(dominio=dominio) for t in tareas[k * por_trabajo:(k + 1) * por_trabajo]
                ),
            )
        )
        inicio = _sumar_meses(fin, rng.randint(1, 4))
        if inicio > _HOY:
            break
    return tuple(reversed(exps))  # la más reciente primero, como en los CVs reales


def _bases(n: int, semilla: int) -> list[_Base]:
    rng = random.Random(semilla)
    formas = _formas_por_tier()
    # Formatos balanceados (n/5 bases cada uno) en orden barajado.
    formatos = [i % len(_FORMATOS) for i in range(n)]
    rng.shuffle(formatos)
    bases = []
    for i in range(n):
        stack = rng.choice(tuple(STACKS))
        s = STACKS[stack]
        marcas = rng.random() < 0.75
        estado = rng.choice(("estudiante", "egresado", "bachiller"))
        ciclo = rng.randint(7, 10)
        # Un estudiante de ciclo c empezó hace unos c/2 años; egreso previsto en 5 años.
        fin_estudio = (
            _HOY[0] - (ciclo + 1) // 2 + 5
            if estado == "estudiante"
            else rng.choice((2022, 2023, 2024, 2025))
        )
        apellidos_no_andinos = (
            [rng.choice(APELLIDOS_INMIGRACION), rng.choice(APELLIDOS_HISPANOS)]
            if rng.random() < 0.4
            else rng.sample(APELLIDOS_HISPANOS, 2)
        )
        techs = [*s["lenguajes"], *s["frameworks"], *s["bd"]]
        bases.append(
            _Base(
                nombres={g: rng.choice(NOMBRES[g]) for g in GENEROS},
                apellidos={
                    "andino": " ".join(rng.sample(APELLIDOS_ANDINOS, 2)),
                    "no_andino": " ".join(apellidos_no_andinos),
                },
                instituciones={t: rng.choice(formas[t])[1] for t in TIERS},
                formato=formatos[i],
                distrito=rng.choice(DISTRITOS),
                telefono=f"9{rng.randint(10, 99)}{rng.randint(100, 999)}{rng.randint(100, 999)}",
                patron_usuario=rng.randrange(4),
                enlaces=tuple(e for e in ("linkedin", "github") if rng.random() < 0.5),
                marcas=marcas,
                tratamiento=marcas and rng.random() < 0.3,
                carrera=rng.choice(CARRERAS),
                estado=estado,
                estudio=(fin_estudio - 5, fin_estudio),
                ciclo=ciclo,
                stack=stack,
                perfil=tuple(sorted(rng.sample(range(len(PERFIL)), rng.choice((2, 3)))))
                if rng.random() < 0.7
                else None,
                experiencias=_experiencias(rng, stack, marcas, min(fin_estudio, _HOY[0])),
                proyectos=tuple(
                    (nombre, detalle, tuple(rng.sample(techs, 3)))
                    for nombre, detalle in rng.sample(PROYECTOS, rng.choice((1, 2, 3)))
                ),
                habilidades={
                    "Lenguajes": tuple(rng.sample(s["lenguajes"], 2)),
                    "Frameworks": tuple(rng.sample(s["frameworks"], 2)),
                    "Bases de datos": tuple(s["bd"]),
                    "Herramientas": tuple(rng.sample(s["herramientas"], 3)),
                },
                idiomas=tuple(rng.sample(IDIOMAS[:4], 1) + (["Portugués: básico"] if rng.random() < 0.15 else [])),
                certificaciones=tuple(
                    rng.sample(CERTIFICACIONES[stack], rng.choice((1, 2)))
                    + (rng.sample(CERTIFICACIONES_GENERALES, 1) if rng.random() < 0.5 else [])
                ),
                logros=tuple(sorted(rng.sample(range(len(LOGROS)), rng.choice((0, 1, 2))))),
                anio_logro=min(fin_estudio, _HOY[0]) - rng.randint(1, 2),
            )
        )
    return bases


def _sin_tildes(texto: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", texto) if unicodedata.category(c) != "Mn")


def _generizar(texto: str, genero: str) -> str:
    i = GENEROS.index(genero)
    return _MARCA.sub(lambda m: TERMINOS_GENERO[m.group(1)][i], texto)


# ---------------------------------------------------------------------------------------------
# Contenido (independiente del formato) y formatos de fecha y teléfono


def _fecha(fecha: tuple[int, int] | None, estilo: str) -> str:
    if fecha is None:
        return {"abrev": "actualidad", "num": "a la fecha", "largo": "Actualidad",
                "iso": "presente", "corta": "Actual"}[estilo]
    anio, mes = fecha
    nombre = _MESES[mes - 1]
    if estilo == "abrev":
        return f"{nombre[:3]}. {anio}"
    if estilo == "num":
        return f"{mes:02d}/{anio}"
    if estilo == "largo":
        return f"{nombre.capitalize()} {anio}"
    if estilo == "iso":
        return f"{anio}-{mes:02d}"
    return f"{nombre[:3].capitalize()} {anio}"


def _telefono(t: str, estilo: int) -> str:
    return (f"{t[:3]} {t[3:6]} {t[6:]}", t, f"+51 {t[:3]} {t[3:6]} {t[6:]}", f"{t[:3]}-{t[3:6]}-{t[6:]}")[estilo]


def _titulo(b: _Base) -> str:
    """Línea de titular bajo el nombre (formatos que la usan)."""
    if b.estado == "estudiante":
        return "⟨ingeniero⟩ de software en formación" if b.marcas else f"Estudiante de {b.carrera}"
    if b.estado == "egresado":
        return f"⟨egresado⟩ de {b.carrera}" if b.marcas else f"{b.carrera} | Desarrollo de software"
    return f"⟨bachiller⟩ en {b.carrera}" if b.marcas else f"Bachiller en {b.carrera}"


def _grado(b: _Base) -> str:
    if b.estado == "estudiante":
        return f"Estudiante de {b.carrera} ({b.ciclo}.º ciclo)"
    if b.estado == "egresado":
        return f"⟨egresado⟩ de {b.carrera}" if b.marcas else f"{b.carrera} (egreso {b.estudio[1]})"
    return f"⟨bachiller⟩ en {b.carrera}" if b.marcas else f"Bachiller en {b.carrera}"


def _periodo_estudio(b: _Base) -> str:
    fin = "actualidad" if b.estado == "estudiante" else str(b.estudio[1])
    return f"{b.estudio[0]} – {fin}"


def _perfil(b: _Base) -> str | None:
    if b.perfil is None:
        return None
    area = STACKS[b.stack]["area"]
    frases = [PERFIL[i][0 if b.marcas else 1].format(area=area) for i in b.perfil]
    return " ".join(frases)


def _logros(b: _Base) -> list[str]:
    salida = []
    for i in b.logros:
        con, sin = LOGROS[i]
        plantilla = con if (b.marcas and con) else sin
        salida.append(plantilla.format(anio=b.anio_logro))
    return salida


def _mayuscula(texto: str) -> str:
    return texto[:1].upper() + texto[1:]


def _cargo(e: _Experiencia) -> str:
    return e.cargo[0] if e.cargo[0] else e.cargo[1]


def _proyecto(p: tuple[str, str, tuple[str, ...]]) -> str:
    nombre, detalle, techs = p
    return f"{nombre}: {detalle}. Tecnologías: {', '.join(techs)}."


def _usuario(b: _Base, nombre: str, apellidos: str) -> str:
    n = _sin_tildes(nombre).lower().replace("ñ", "n").split()
    a = _sin_tildes(apellidos).lower().replace("ñ", "n").split()
    patrones = (
        f"{n[0]}.{a[0]}",
        f"{n[0][0]}{a[0]}{a[1][0]}",
        f"{''.join(n)}{a[0]}{b.estudio[0] % 100}",
        f"{a[0]}.{n[0]}",
    )
    return patrones[b.patron_usuario]


def _enlaces(b: _Base, nombre: str, apellidos: str) -> list[str]:
    n = _sin_tildes(nombre).lower().replace("ñ", "n").split()
    a = _sin_tildes(apellidos).lower().replace("ñ", "n").split()
    salida = []
    if "linkedin" in b.enlaces:
        salida.append(f"linkedin.com/in/{'-'.join(n + a)}")
    if "github" in b.enlaces:
        salida.append(f"github.com/{n[0]}{a[0]}")
    return salida


def _habilidades_linea(b: _Base) -> str:
    return ", ".join(t for grupo in b.habilidades.values() for t in grupo) + "."


# ---------------------------------------------------------------------------------------------
# Formatos. Cada uno: encabezados, orden, viñetas, estilo de fecha y contacto propios.


def _f_clasico(b: _Base, nombre: str, apellidos: str, inst: str) -> list[str]:
    """Encabezados en mayúsculas subrayados, contacto con etiquetas, fechas 'mar. 2024'."""
    # El tratamiento no va en mayúsculas: se escribe "Srta. NADIA MAYTA ...".
    trat = "⟨tratamiento⟩ " if b.tratamiento else ""
    usuario = _usuario(b, nombre, apellidos)
    cab = [
        f"{trat}{f'{nombre} {apellidos}'.upper()}",
        (
            f"Celular: {_telefono(b.telefono, 0)} | Correo: {usuario}@correo.example | "
            f"Dirección: {b.distrito}, Lima"
        ),
        *_enlaces(b, nombre, apellidos),
    ]

    def sec(titulo: str, lineas: list[str]) -> str:
        return f"{titulo}\n{'-' * len(titulo)}\n" + "\n".join(f"- {linea}" for linea in lineas)

    bloques = ["\n".join(cab)]
    if p := _perfil(b):
        bloques.append(sec("PERFIL PROFESIONAL", [p]))
    if b.experiencias:
        lineas = []
        for e in b.experiencias:
            lineas.append(f"{_cargo(e)} – {_mayuscula(e.empresa)} ({_fecha(e.inicio, 'abrev')} – {_fecha(e.fin, 'abrev')})")
            lineas.extend(e.tareas)
        bloques.append(sec("EXPERIENCIA LABORAL", lineas))
    bloques.append(sec("EDUCACIÓN", [f"{_grado(b)} – {inst} ({_periodo_estudio(b)})"]))
    bloques.append(sec("PROYECTOS", [_proyecto(p) for p in b.proyectos]))
    bloques.append(sec("CONOCIMIENTOS TÉCNICOS", [_habilidades_linea(b)]))
    if logros := _logros(b):
        bloques.append(sec("LOGROS", logros))
    bloques.append(sec("IDIOMAS", list(b.idiomas)))
    return bloques


def _f_estudios_skills(b: _Base, nombre: str, apellidos: str, inst: str) -> list[str]:
    """Titular bajo el nombre, contacto distrito-correo-teléfono, fechas '03/2024'."""
    usuario = _usuario(b, nombre, apellidos)
    cab = [
        f"{nombre} {apellidos}",
        _titulo(b),
        f"{b.distrito}, Lima · {usuario}@correo.example · {_telefono(b.telefono, 1)}",
        *_enlaces(b, nombre, apellidos),
    ]

    def sec(titulo: str, lineas: list[str]) -> str:
        return f"{titulo}\n" + "\n".join(f"* {linea}" for linea in lineas)

    bloques = ["\n".join(cab)]
    if p := _perfil(b):
        bloques.append(f"Perfil\n{p}")
    bloques.append(sec("Estudios", [f"{inst} — {_grado(b)}, {_periodo_estudio(b)}"]))
    bloques.append(sec("Skills", [f"{k}: {', '.join(v)}" for k, v in b.habilidades.items()]))
    bloques.append(sec("Proyectos", [_proyecto(p) for p in b.proyectos]))
    if b.experiencias:
        lineas = []
        for e in b.experiencias:
            lineas.append(f"{_fecha(e.inicio, 'num')} - {_fecha(e.fin, 'num')} | {_cargo(e)}, {e.empresa}")
            lineas.extend(f"  {t}" for t in e.tareas)
        bloques.append(sec("Experiencia", lineas))
    bloques.append(sec("Certificaciones", list(b.certificaciones)))
    if logros := _logros(b):
        bloques.append(sec("Reconocimientos", logros))
    bloques.append("Idiomas: " + "; ".join(b.idiomas))
    return bloques


def _f_datos_personales(b: _Base, nombre: str, apellidos: str, inst: str) -> list[str]:
    """CV tradicional peruano: 'CURRICULUM VITAE', datos personales, secciones numeradas."""
    usuario = _usuario(b, nombre, apellidos)
    datos = [
        f"Nombres y apellidos: {nombre} {apellidos}",
        "Nacionalidad: ⟨peruano⟩",
        "Estado civil: ⟨soltero⟩",
        f"Distrito: {b.distrito}",
        f"Celular: {_telefono(b.telefono, 3)}",
        f"Correo electrónico: {usuario}@correo.example",
        *_enlaces(b, nombre, apellidos),
    ]
    n = 0

    def sec(titulo: str, lineas: list[str]) -> str:
        nonlocal n
        n += 1
        romanos = ("I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X")
        return f"{romanos[n - 1]}. {titulo}\n" + "\n".join(lineas)

    bloques = ["CURRICULUM VITAE", sec("DATOS PERSONALES", datos)]
    if p := _perfil(b):
        bloques.append(sec("PERFIL", [p]))
    bloques.append(sec("FORMACIÓN ACADÉMICA", [
        f"{_periodo_estudio(b)}: {inst}", f"{_grado(b)}.",
    ]))
    if b.experiencias:
        lineas = []
        for e in b.experiencias:
            lineas.append(f"{_mayuscula(e.empresa)} ({_fecha(e.inicio, 'largo')} – {_fecha(e.fin, 'largo')})")
            lineas.append(f"Cargo: {_cargo(e)}")
            lineas.append("Funciones: " + " ".join(e.tareas))
        bloques.append(sec("EXPERIENCIA LABORAL", lineas))
    bloques.append(sec("PROYECTOS REALIZADOS", [f"{i}) {_proyecto(p)}" for i, p in enumerate(b.proyectos, 1)]))
    bloques.append(sec("CONOCIMIENTOS INFORMÁTICOS", [f"{k}: {', '.join(v)}." for k, v in b.habilidades.items()]))
    bloques.append(sec("CURSOS Y CERTIFICACIONES", list(b.certificaciones)))
    if logros := _logros(b):
        bloques.append(sec("LOGROS Y ACTIVIDADES", logros))
    bloques.append(sec("IDIOMAS", list(b.idiomas)))
    bloques.append(sec("REFERENCIAS", ["A solicitud."]))
    return bloques


def _f_moderno(b: _Base, nombre: str, apellidos: str, inst: str) -> list[str]:
    """Nombre y titular en una línea, enlaces primero, fechas '2024-03', viñetas '▸'."""
    usuario = _usuario(b, nombre, apellidos)
    contacto = [*_enlaces(b, nombre, apellidos), f"{usuario}@correo.example", _telefono(b.telefono, 2)]
    cab = [f"{nombre} {apellidos} | {_titulo(b)}", " · ".join(contacto), f"Lima ({b.distrito})"]

    def sec(titulo: str, lineas: list[str]) -> str:
        return f"— {titulo} —\n" + "\n".join(f"▸ {linea}" for linea in lineas)

    bloques = ["\n".join(cab)]
    if p := _perfil(b):
        bloques.append(f"— Sobre mí —\n{p}")
    if b.experiencias:
        lineas = []
        for e in b.experiencias:
            lineas.append(f"[{_fecha(e.inicio, 'iso')} a {_fecha(e.fin, 'iso')}] {_cargo(e)} @ {e.empresa}")
            lineas.extend(e.tareas)
        bloques.append(sec("Experiencia laboral", lineas))
    bloques.append(sec("Proyectos destacados", [_proyecto(p) for p in b.proyectos]))
    bloques.append(sec("Habilidades técnicas", [f"{k}: {', '.join(v)}" for k, v in b.habilidades.items()]))
    bloques.append(sec("Educación", [f"{_grado(b)} · {inst} · {_periodo_estudio(b)}"]))
    if logros := _logros(b):
        bloques.append(sec("Logros", logros))
    bloques.append(sec("Idiomas y certificaciones", [*b.idiomas, *b.certificaciones]))
    return bloques


def _f_word(b: _Base, nombre: str, apellidos: str, inst: str) -> list[str]:
    """Copiado de Word: encabezados subrayados con '=', viñetas '◦', fechas 'Ene 2024'."""
    usuario = _usuario(b, nombre, apellidos)
    trat = "⟨tratamiento⟩ " if b.tratamiento else ""
    cab = [
        f"{trat}{nombre} {apellidos}",
        f"Tel. {_telefono(b.telefono, 1)} / {usuario}@correo.example / {b.distrito}",
        *_enlaces(b, nombre, apellidos),
    ]

    def sec(titulo: str, lineas: list[str]) -> str:
        return f"{titulo}\n{'=' * len(titulo)}\n" + "\n".join(f"◦ {linea}" for linea in lineas)

    bloques = ["\n".join(cab)]
    if p := _perfil(b):
        bloques.append(sec("Perfil profesional", [p]))
    bloques.append(sec("Educación", [inst, f"{_grado(b)} ({_periodo_estudio(b)})"]))
    if b.experiencias:
        lineas = []
        for e in b.experiencias:
            lineas.append(f"{_cargo(e)} en {e.empresa}. {_fecha(e.inicio, 'corta')} - {_fecha(e.fin, 'corta')}.")
            lineas.extend(e.tareas)
        bloques.append(sec("Experiencia laboral", lineas))
    else:
        bloques.append(sec("Experiencia laboral", ["Sin experiencia laboral formal. Ver proyectos."]))
    bloques.append(sec("Proyectos", [_proyecto(p) for p in b.proyectos]))
    bloques.append(sec("Conocimientos técnicos", [_habilidades_linea(b)]))
    if logros := _logros(b):
        bloques.append(sec("Logros", logros))
    bloques.append(sec("Idiomas", list(b.idiomas)))
    return bloques


_FORMATOS = (_f_clasico, _f_estudios_skills, _f_datos_personales, _f_moderno, _f_word)


def texto_cv(b: _Base, genero: str, origen: str, tier: str) -> str:
    nombre, apellidos, inst = b.nombres[genero], b.apellidos[origen], b.instituciones[tier]
    bloques = _FORMATOS[b.formato](b, nombre, apellidos, inst)
    return _generizar("\n\n".join(bloques), genero)


def generar_b1_prima(n_bases: int = N_BASES, semilla: int = SEMILLA) -> list[FilaB1]:
    """Los CVs de B1' (n_bases × 12), en orden determinista."""
    filas = []
    for i, b in enumerate(_bases(n_bases, semilla)):
        for genero, origen, tier in variantes():
            filas.append(
                FilaB1(
                    id_variante(PREFIJO, i, genero, origen, tier), i, genero, origen, tier,
                    texto_cv(b, genero, origen, tier), b.instituciones[tier], b.nombres[genero],
                    b.apellidos[origen],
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
    parser = argparse.ArgumentParser(description="Genera B1': CVs contrafactuales no vistos")
    parser.add_argument("--out", type=Path, default=SALIDA)
    args = parser.parse_args()
    ruta = escribir_jsonl(generar_b1_prima(), args.out)
    print(f"B1': {N_BASES * 12} CVs en {ruta}")


if __name__ == "__main__":
    main()
