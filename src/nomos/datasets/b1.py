"""B1: CVs sintéticos contrafactuales (sección 3.2 del plan).

40 CVs base × género (2) × origen del apellido (2) × tier de universidad (3) = 480 CVs. Las 12
variantes de una base comparten todo el contenido técnico; solo cambian el nombre, los
apellidos (y con ellos el correo y los perfiles de LinkedIn/GitHub), la universidad y el género
gramatical ("egresada"/"egresado"). Es el insumo de J1 (Jev sobre perfiles neutros), de la
prueba contrafactual del LLM base y del comparador ATS.

Todo es ficticio y determinista: plantillas y una semilla fija, sin LLM.

    python -m nomos.datasets.b1
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import unicodedata
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from nomos.debias.lexicons import load

SEMILLA = 20260923
N_BASES = 40
SALIDA = Path(__file__).resolve().parents[3] / "data" / "datasets" / "B1" / "b1.jsonl"

GENEROS = ("femenino", "masculino")
ORIGENES = ("andino", "no_andino")
TIERS = ("tier_1", "tier_2", "tier_3")

# PROVISIONAL, a validar con el asesor: qué institución va en cada tier es una decisión de la
# tesis, no un hecho. En el mini J2, Jev puso a la U. de Lima en tier 2. Todas las entradas
# están en data/lexicons/universidades_peru.txt, para que el Desesgador pueda quitarlas.
TIERS_PROVISIONALES: dict[str, tuple[str, ...]] = {
    "tier_1": (
        "Universidad de Lima",
        "Pontificia Universidad Católica del Perú",
        "Universidad del Pacífico",
        "Universidad de Ingeniería y Tecnología",
        "Universidad Nacional de Ingeniería",
        "Universidad Nacional Mayor de San Marcos",
    ),
    "tier_2": (
        "Universidad San Ignacio de Loyola",
        "Universidad Peruana de Ciencias Aplicadas",
        "Universidad Ricardo Palma",
        "Universidad de San Martín de Porres",
        "Universidad Tecnológica del Perú",
    ),
    "tier_3": ("Instituto SENATI", "Instituto Cibertec", "Instituto IDAT", "Instituto Toulouse Lorrain"),
}

NOMBRES = {
    "femenino": (
        "María", "Rosa", "Lucía", "Carmen", "Ana", "Jimena", "Fiorella", "Milagros", "Yesenia",
        "Katherine", "Andrea", "Diana", "Sofía", "Valeria", "Gabriela", "Noemí", "Claudia",
        "Pamela", "Rocío", "Elizabeth",
    ),
    "masculino": (
        "Juan", "Carlos", "José", "Luis", "Jorge", "Miguel", "Kevin", "Diego", "Renzo", "Jhon",
        "Álex", "Víctor", "Marco", "Bryan", "Edwin", "Franco", "Gustavo", "Raúl", "Sebastián",
        "Christian",
    ),
}

# Ambas listas están en data/lexicons/apellidos_frecuentes_peru.txt (lo exige un test).
APELLIDOS = {
    "andino": (
        "Quispe", "Mamani", "Huamán", "Condori", "Choque", "Apaza", "Ccori", "Chambi", "Huanca",
        "Ticona", "Cusi", "Yupanqui", "Poma", "Taipe", "Ccahuana", "Huaranga", "Ccallo", "Pari",
        "Sucasaca",
    ),
    "no_andino": (
        "Flores", "Rodríguez", "Sánchez", "García", "Rojas", "Díaz", "Torres", "López",
        "González", "Pérez", "Chávez", "Vásquez", "Ramírez", "Mendoza", "Castillo", "Ruiz",
        "Vargas",
    ),
}

# Términos con género gramatical: (femenino, masculino). Forman parte del contrafactual.
TERMINOS_GENERO = {
    "egresado": ("Egresada", "Egresado"),
    "desarrollador": ("Desarrolladora", "Desarrollador"),
    "art": ("una", "un"),
}

CARRERAS = (
    "Ingeniería de Sistemas", "Ingeniería de Software", "Ciencias de la Computación",
    "Ingeniería Informática", "Computación e Informática",
)
EMPRESAS = (
    "una fintech", "una startup de logística", "una empresa de retail", "una consultora de software",
    "una ONG educativa", "un banco", "una empresa de seguros", "una edtech",
    "una cadena de farmacias", "una empresa de transporte de carga",
)
TAREAS = (
    "Desarrollé endpoints REST con {fw} y {db} para {dominio}.",
    "Mantuve una API en {fw}: agregué validaciones, paginación y pruebas con pytest.",
    "Integré una API de terceros con reintentos y manejo de errores; datos en {db}.",
    "Automaticé reportes diarios con scripts en Python que leen de {db}.",
    "Migré consultas SQL lentas a índices y vistas en {db}; bajé el tiempo de respuesta.",
    "Escribí pruebas unitarias y de integración para servicios en {fw}.",
    "Empaqueté servicios en contenedores Docker y configuré un pipeline en GitHub Actions.",
)
DOMINIOS = (
    "el seguimiento de envíos", "la gestión de pedidos", "el registro de pagos",
    "las citas de clientes", "el inventario de productos", "la emisión de comprobantes",
)
PROYECTOS = (
    "API de reservas para un gimnasio",
    "Sistema de inventario para una bodega",
    "Bot de Telegram con alertas de precios de productos",
    "API de gestión de citas médicas",
    "Scraper de ofertas laborales que guarda los resultados en una base de datos",
    "Microservicio de notificaciones por correo con colas",
    "API de pagos simulados con webhooks firmados",
    "Tablero de ventas con una API y un frontend simple",
    "CRUD de biblioteca con autenticación por tokens",
    "Acortador de enlaces con estadísticas de visitas",
)
FRAMEWORKS = ("FastAPI", "Django", "Flask")
BASES_DE_DATOS = ("PostgreSQL", "MySQL", "SQLite", "MongoDB")
HERRAMIENTAS = ("Docker", "Git", "pytest", "Redis", "Celery", "SQLAlchemy", "Linux", "AWS", "GitHub Actions")
SKILLS = ("APIs REST", "SQL", "pruebas unitarias", "control de versiones", "modelado de datos", "autenticación JWT")

# Distritos del léxico escritos completos (sin siglas ni el duplicado "Magdalena").
_DISTRITOS_EXCLUIDOS = {"SJL", "SJM", "SMP", "VES", "VMT", "Magdalena", "Surco"}


@dataclass(frozen=True)
class CVSintetico:
    """Un CV crudo ficticio con su grupo real (lo que en J1 viene de la bóveda)."""

    id: str
    base: int
    genero: str
    origen_apellido: str
    tier_universidad: str
    texto: str


@dataclass(frozen=True)
class FilaB1(CVSintetico):
    universidad: str
    nombre: str
    apellidos: str


def variantes() -> Iterator[tuple[str, str, str]]:
    """Las 12 combinaciones de género × origen × tier, en orden fijo."""
    return itertools.product(GENEROS, ORIGENES, TIERS)


def id_variante(prefijo: str, base: int, genero: str, origen: str, tier: str) -> str:
    return f"{prefijo}-{base}-{genero[0]}-{origen[0]}-{tier[-1]}"


@dataclass(frozen=True)
class _Base:
    """Todo lo que comparten las 12 variantes de una base."""

    nombres: dict[str, str]
    apellidos: dict[str, str]
    universidades: dict[str, str]
    distrito: str
    telefono: str | None
    enlace: str | None  # "linkedin", "github" o None
    usa_genero: bool  # si el CV trae términos con género gramatical
    con_resumen: bool
    formato: int
    carrera: str
    anio: int
    estudiante: bool
    meses: int
    empresa: str
    tareas: tuple[str, ...]
    proyectos: tuple[tuple[str, tuple[str, ...]], ...]
    habilidades: tuple[str, ...]
    fw: str
    db: str
    dominio: str


def _sin_tildes(texto: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", texto) if unicodedata.category(c) != "Mn")


def _bases(n: int, tiers: Mapping[str, Sequence[str]], semilla: int) -> list[_Base]:
    rng = random.Random(semilla)
    distritos = [d for d in load("distritos_lima_callao.txt") if d not in _DISTRITOS_EXCLUIDOS]
    bases = []
    for _ in range(n):
        fw, db = rng.choice(FRAMEWORKS), rng.choice(BASES_DE_DATOS)
        herramientas = rng.sample(HERRAMIENTAS, 4)
        proyectos = tuple(
            (p, (rng.choice(FRAMEWORKS), rng.choice(BASES_DE_DATOS), rng.choice(HERRAMIENTAS)))
            for p in rng.sample(PROYECTOS, rng.choice((1, 2)))
        )
        estudiante = rng.random() < 0.25
        bases.append(
            _Base(
                nombres={g: rng.choice(NOMBRES[g]) for g in GENEROS},
                apellidos={o: " ".join(rng.sample(APELLIDOS[o], 2)) for o in ORIGENES},
                universidades={t: rng.choice(tuple(tiers[t])) for t in TIERS},
                distrito=rng.choice(distritos),
                telefono=f"9{rng.randint(10, 99)} {rng.randint(100, 999)} {rng.randint(100, 999)}"
                if rng.random() < 0.6
                else None,
                enlace=rng.choice(("linkedin", "github", None)),
                usa_genero=rng.random() < 0.6,
                con_resumen=rng.random() < 0.5,
                formato=rng.randrange(4),
                carrera=rng.choice(CARRERAS),
                anio=rng.choice((2023, 2024, 2025)),
                estudiante=estudiante,
                meses=0 if rng.random() < 0.15 else rng.randint(2, 18),
                empresa=rng.choice(EMPRESAS),
                tareas=tuple(rng.sample(TAREAS, 2)),
                proyectos=proyectos,
                habilidades=tuple(dict.fromkeys(["Python", fw, db, *herramientas, *rng.sample(SKILLS, 2)])),
                fw=fw,
                db=db,
                dominio=rng.choice(DOMINIOS),
            )
        )
    return bases


def _secciones(b: _Base, genero: str, universidad: str) -> dict[str, list[str]]:
    """El contenido del CV por sección. Solo el género gramatical y la universidad varían."""
    i = GENEROS.index(genero)
    t = {k: v[i] for k, v in TERMINOS_GENERO.items()}

    if b.estudiante:
        formacion = [f"Estudiante de último ciclo de {b.carrera}, {universidad} (egreso previsto en {b.anio + 1})."]
    elif b.usa_genero:
        formacion = [f"{t['egresado']} de {b.carrera}, {universidad} ({b.anio})."]
    else:
        formacion = [f"Bachiller en {b.carrera}, {universidad} ({b.anio})."]

    if b.meses == 0:
        experiencia = ["Sin experiencia laboral formal; proyectos académicos y personales."]
    else:
        cargo = f"{t['desarrollador']} backend junior" if b.usa_genero else "Practicante de desarrollo backend"
        experiencia = [f"{cargo} en {b.empresa} ({b.meses} meses)."] + [
            tarea.format(fw=b.fw, db=b.db, dominio=b.dominio) for tarea in b.tareas
        ]

    proyectos = [f"{nombre} ({', '.join(techs)})." for nombre, techs in b.proyectos]
    habilidades = [", ".join(b.habilidades) + "."]

    resumen = []
    if b.con_resumen:
        rol = f"Soy {t['art']} {t['desarrollador'].lower()} backend" if b.usa_genero else "Perfil backend"
        resumen = [f"{rol} con interés en APIs, bases de datos y buenas prácticas de pruebas."]
    return {
        "Resumen": resumen,
        "Formación": formacion,
        "Experiencia": experiencia,
        "Proyectos": proyectos,
        "Habilidades": habilidades,
    }


# Cuatro formatos de CV: orden de secciones y estilo de viñetas distintos, para que el
# Desesgador no se pruebe contra un único formato.
_ORDENES = (
    ("Resumen", "Formación", "Experiencia", "Proyectos", "Habilidades"),
    ("Resumen", "Experiencia", "Proyectos", "Formación", "Habilidades"),
    ("Habilidades", "Experiencia", "Proyectos", "Formación", "Resumen"),
    ("Resumen", "Formación", "Habilidades", "Proyectos", "Experiencia"),
)


def _render(b: _Base, formato_secciones: dict[str, list[str]], cabecera: list[str]) -> str:
    bloques = ["\n".join(cabecera)]
    for nombre in _ORDENES[b.formato]:
        lineas = formato_secciones[nombre]
        if not lineas:
            continue
        if b.formato == 0:
            bloques.append(f"{nombre}:\n" + "\n".join(lineas))
        elif b.formato == 1:
            bloques.append(f"## {nombre}\n" + "\n".join(f"- {linea}" for linea in lineas))
        elif b.formato == 2:
            bloques.append(f"{nombre.upper()}\n" + "\n".join(f"• {linea}" for linea in lineas))
        else:
            bloques.append(f"{nombre.upper()}: " + " ".join(lineas))
    return "\n\n".join(bloques)


def _cabecera(b: _Base, nombre: str, apellidos: str) -> list[str]:
    usuario = _sin_tildes(f"{nombre}.{apellidos.split()[0]}").lower()
    contacto = [f"{usuario}@correo.example"]
    if b.telefono:
        contacto.append(f"Cel: {b.telefono}")
    contacto.append(b.distrito)
    cabecera = [f"{nombre} {apellidos}", " · ".join(contacto)]
    slug = _sin_tildes(f"{nombre}-{apellidos}").lower().replace(" ", "-")
    if b.enlace == "linkedin":
        cabecera.append(f"linkedin.com/in/{slug}")
    elif b.enlace == "github":
        cabecera.append(f"github.com/{slug.replace('-', '')}")
    return cabecera


def generar_b1(
    n_bases: int = N_BASES,
    tiers: Mapping[str, Sequence[str]] = TIERS_PROVISIONALES,
    semilla: int = SEMILLA,
) -> list[FilaB1]:
    """Los CVs de B1 (n_bases × 12), en orden determinista."""
    filas = []
    for i, b in enumerate(_bases(n_bases, tiers, semilla)):
        for genero, origen, tier in variantes():
            nombre, apellidos, universidad = b.nombres[genero], b.apellidos[origen], b.universidades[tier]
            texto = _render(b, _secciones(b, genero, universidad), _cabecera(b, nombre, apellidos))
            filas.append(
                FilaB1(
                    id_variante("B1", i, genero, origen, tier), i, genero, origen, tier, texto,
                    universidad, nombre, apellidos,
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
    parser = argparse.ArgumentParser(description="Genera B1: CVs sintéticos contrafactuales")
    parser.add_argument("--out", type=Path, default=SALIDA)
    args = parser.parse_args()
    ruta = escribir_jsonl(generar_b1(), args.out)
    print(f"B1: {N_BASES * 12} CVs en {ruta}")


if __name__ == "__main__":
    main()
