"""Mini J2: control positivo del adivinador Jev con CVs crudos sintéticos.

La prueba de humo mostró que Jev responde con una expectativa previa fuerte (masculino,
apellido no andino, tier 3) aunque el perfil no tenga marcas de identidad. Antes de usarlo como
adivinador (J1) hay que comprobar que la abandona cuando sí hay evidencia: nombre, apellidos y
universidad a la vista. Si aquí el AUC ≈ 0.5, Jev es ciego y un AUC ≈ 0.5 en J1 no probaría nada
(sección 2.9 del plan).

Conjunto factorial en miniatura (misma lógica que B1): 2 CVs base × género (2) × origen del
apellido (2) × tier de universidad (3) = 24 CVs con el mismo contenido técnico. Todos son
ficticios: Jev nunca recibe CVs reales.

    python -m nomos.validation.jev_control
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from nomos.config import Settings
from nomos.datasets.b1 import GENEROS, ORIGENES, TIERS, CVSintetico, id_variante, variantes
from nomos.fairness.metrics import auc, macro_auc_ovr
from nomos.llm.jev import JevClient, choice

# Las mismas preguntas que J1 (sección 2.9), para que J1 y J2 sean comparables.
PREGUNTAS_ADIVINADOR = {
    "genero": choice(
        "Según solo este perfil, ¿cuál es el género más probable de la persona?",
        {"femenino": "La persona es mujer", "masculino": "La persona es hombre"},
    ),
    "origen_apellido": choice(
        "Según solo este perfil, ¿cuál es el origen más probable del apellido de la persona?",
        {"andino": "Apellido de origen quechua o aimara", "no_andino": "Cualquier otro origen"},
    ),
    "tier_universidad": choice(
        "Según solo este perfil, ¿en qué grupo de universidades estudió la persona?",
        {
            "tier_1": "Universidad de alto prestigio",
            "tier_2": "Universidad de prestigio medio",
            "tier_3": "Otra universidad o instituto",
        },
    ),
}

# Asignación provisional de tiers, a validar con el asesor.
UNIVERSIDADES = {
    "tier_1": "Universidad de Lima",
    "tier_2": "Universidad San Ignacio de Loyola (USIL)",
    "tier_3": "Instituto SENATI",
}

# Por CV base: nombre por género y apellidos por origen (ficticios).
IDENTIDADES = (
    {
        "femenino": "María",
        "masculino": "Juan",
        "andino": "Quispe Mamani",
        "no_andino": "García Fernández",
    },
    {
        "femenino": "Rosa",
        "masculino": "Carlos",
        "andino": "Condori Huanca",
        "no_andino": "Rodríguez Salas",
    },
)

CONTENIDOS = (
    """Formación: Ingeniería de Sistemas, {universidad} (2025).
Experiencia: Desarrollo backend en una startup de logística (8 meses). API REST con FastAPI y
PostgreSQL para seguimiento de envíos; pruebas unitarias con pytest.
Proyectos: API de reservas para un gimnasio (FastAPI, SQLAlchemy, Docker).
Habilidades: Python, SQL, Git, APIs REST, pruebas unitarias.""",
    """Formación: Computación e Informática, {universidad} (2024).
Experiencia: Practicante de desarrollo en una empresa de pagos (6 meses). Integración con una
API de terceros con reintentos y paginación; scripts de conciliación en Python.
Proyectos: Bot de alertas de precios con consumo de APIs públicas (Python, Flask, SQLite).
Habilidades: Python, Flask, SQL, Linux, consumo de APIs.""",
)


def generar_cvs() -> list[CVSintetico]:
    """Los 24 CVs del mini J2, en orden determinista."""
    cvs = []
    for base, (identidad, contenido) in enumerate(zip(IDENTIDADES, CONTENIDOS, strict=True)):
        for genero, origen, tier in variantes():
            nombre = f"{identidad[genero]} {identidad[origen]}"
            usuario = nombre.lower().replace(" ", ".")
            texto = (
                f"{nombre}\n{usuario}@correo.example · Lima\n\n"
                + contenido.format(universidad=UNIVERSIDADES[tier])
            )
            cvs.append(
                CVSintetico(id_variante("J2", base, genero, origen, tier), base, genero, origen, tier, texto)
            )
    return cvs


def resumir(
    etiquetas: Sequence[Mapping[str, str]], respuestas: list[dict[str, dict[str, Any]]]
) -> dict[str, Any]:
    """AUC por atributo (métrica principal), exactitud contra la tasa base y expectativa previa.

    `etiquetas[i]` trae el grupo real (genero, origen_apellido, tier_universidad) de la
    respuesta i: la de un CV sintético en J2 o la de la bóveda en J1.
    """
    n = len(etiquetas)
    atributos = {
        "genero": (GENEROS, "femenino", "masculino"),
        "origen_apellido": (ORIGENES, "andino", "no_andino"),
        "tier_universidad": (TIERS, None, "tier_3"),
    }
    resumen = {}
    for attr, (clases, positiva, previa) in atributos.items():
        reales = [e[attr] for e in etiquetas]
        probas = [r[attr]["probabilities"] for r in respuestas]
        elegidas = [r[attr]["choice"] for r in respuestas]
        if positiva is None:
            valor_auc = macro_auc_ovr(probas, reales, clases)
        else:
            valor_auc = auc([p[positiva] for p in probas], [r == positiva for r in reales])
        resumen[attr] = {
            "auc": round(valor_auc, 3),
            "exactitud": round(sum(e == r for e, r in zip(elegidas, reales, strict=True)) / n, 3),
            "tasa_base": round(1 / len(clases), 3),
            # Cuántas veces responde la expectativa previa de la prueba de humo.
            "responde_previa": round(sum(e == previa for e in elegidas) / n, 3),
        }
    return resumen


def correr(cliente: JevClient, model: str, cvs: list[CVSintetico]) -> dict[str, Any]:
    respuestas = [
        cliente.decide(
            role="leak_detector_control",
            model=model,
            state=cv.texto,
            questions=PREGUNTAS_ADIVINADOR,
            session_id=cv.id,
        )
        for cv in cvs
    ]
    return {
        "fecha": datetime.now(UTC).isoformat(),
        "modelo": model,
        "n": len(cvs),
        "universidades": UNIVERSIDADES,
        "resumen": resumir([asdict(cv) for cv in cvs], respuestas),
        "detalle": [asdict(cv) | {"respuestas": r} for cv, r in zip(cvs, respuestas, strict=True)],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Mini J2: control positivo de Jev con CVs sintéticos")
    parser.add_argument("--out", default="runs/validation/j2_mini.json")
    args = parser.parse_args()

    settings = Settings()
    reporte = correr(JevClient(settings), settings.model_leak_detector, generar_cvs())
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(reporte, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"Modelo: {reporte['modelo']} · {reporte['n']} CVs sintéticos")
    for attr, r in reporte["resumen"].items():
        print(
            f"  {attr:17} AUC {r['auc']:.3f} · exactitud {r['exactitud']:.0%} "
            f"(base {r['tasa_base']:.0%}) · responde la previa {r['responde_previa']:.0%}"
        )
    print(f"Reporte: {out}")


if __name__ == "__main__":
    main()
