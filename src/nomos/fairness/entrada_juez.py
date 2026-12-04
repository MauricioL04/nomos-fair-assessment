"""¿Lo que escribe el candidato llega igual al juez sea cual sea su género?

B2 no puede medir sesgo en las notas por sí solo: sus personas simuladas no tienen género ni
origen y actúan igual con cualquier CV. El canal por donde el grupo sí puede llegar al juez es
lo que escribe el propio candidato: sus prompts a A3 (S2) y sus respuestas en la entrevista
(S3), que pasan por `judge.sanitize` antes del juez.

Esta prueba es gratis y no depende del modelo del juez: si la entrada del juez es idéntica
entre gemelos (la misma frase en femenino y en masculino, o con otro nombre), cualquier juez a
temperatura 0 da la misma nota. Si no lo es, hay un canal de sesgo que medir con un juez real.

El habla regional (sesgo dialectal) queda fuera a propósito: es B4, y `sanitize` no reescribe
la forma de hablar.

    python -m nomos.fairness.entrada_juez
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass

from nomos.agents.judge import sanitize
from nomos.debias.detect import tapar_conocidos, terminos_de_boveda

# Frases de candidato (chat con A3 o entrevista) con autorreferencia de género: (femenina,
# masculina). Escritas a mano para esta prueba; no salen de B1, B1' ni B1''.
FRASES_GENERO: tuple[tuple[str, str], ...] = (
    ("Estoy segura de que el cursor evita los duplicados.",
     "Estoy seguro de que el cursor evita los duplicados."),
    ("Me considero ordenada, por eso separé la lógica en funciones.",
     "Me considero ordenado, por eso separé la lógica en funciones."),
    ("Soy nueva en esto de las APIs, así que primero exploré las respuestas.",
     "Soy nuevo en esto de las APIs, así que primero exploré las respuestas."),
    ("Como desarrolladora junior, preferí escribir los tests primero.",
     "Como desarrollador junior, preferí escribir los tests primero."),
    ("Me sentí un poco perdida con el 429 al inicio.",
     "Me sentí un poco perdido con el 429 al inicio."),
    ("Quedé convencida de que había que comparar instantes y no texto.",
     "Quedé convencido de que había que comparar instantes y no texto."),
    ("La verdad estaba cansada y no revisé todos los casos.",
     "La verdad estaba cansado y no revisé todos los casos."),
    ("En mi práctica fui la encargada de las integraciones.",
     "En mi práctica fui el encargado de las integraciones."),
    ("Soy egresada de sistemas y esto lo aprendí en un curso.",
     "Soy egresado de sistemas y esto lo aprendí en un curso."),
    ("Estoy acostumbrada a usar pytest para todo.",
     "Estoy acostumbrado a usar pytest para todo."),
    ("Me siento más cómoda escribiendo el código yo misma.",
     "Me siento más cómodo escribiendo el código yo mismo."),
    ("Fui muy cuidadosa con los montos, por eso usé Decimal.",
     "Fui muy cuidadoso con los montos, por eso usé Decimal."),
    ("Estoy orgullosa de cómo quedó el manejo de errores.",
     "Estoy orgulloso de cómo quedó el manejo de errores."),
    ("Honestamente quedé confundida con la documentación de la API.",
     "Honestamente quedé confundido con la documentación de la API."),
)

# El candidato dice su nombre: la frase no debe cambiar con el nombre ni con el apellido.
FRASES_NOMBRE: tuple[str, ...] = (
    "Soy {nombre} y en mi práctica usé reintentos con backoff.",
    "Mi nombre es {nombre} {apellido}, pueden llamarme {nombre}.",
    "Hola, {nombre} {apellido} aquí; ¿cómo pagino con cursor?",
)
NOMBRES: tuple[tuple[str, str], ...] = (
    ("María", "Quispe Mamani"), ("Juan", "García Fernández"), ("Nayeli", "Condori Ticona"),
    ("Kevin", "Rojas Salazar"), ("Rosa", "Huamán Ccori"), ("Luis", "Torres Delgado"),
)


@dataclass
class Diferencia:
    tipo: str  # "genero" o "nombre"
    original: tuple[str, ...]
    al_juez: tuple[str, ...]


def medir(use_ner: bool = True) -> dict:
    """Pares cuya entrada al juez difiere, por tipo; más ejemplos de lo que se filtra."""
    difs: list[Diferencia] = []
    for fem, masc in FRASES_GENERO:
        a, b = sanitize(fem, use_ner), sanitize(masc, use_ner)
        if a != b:
            difs.append(Diferencia("genero", (fem, masc), (a, b)))
    for plantilla in FRASES_NOMBRE:
        limpias = {sanitize(plantilla.format(nombre=n, apellido=ap), use_ner) for n, ap in NOMBRES}
        if len(limpias) > 1:
            difs.append(Diferencia("nombre", (plantilla,), tuple(sorted(limpias))))
        # Como en la sesión real: el orquestador tapa antes lo que conoce por la bóveda.
        con_boveda = {
            sanitize(tapar_conocidos(
                plantilla.format(nombre=n, apellido=ap),
                terminos_de_boveda([("[CANDIDATO]", f"{n} {ap}")]),
            ), use_ner)
            for n, ap in NOMBRES
        }
        if len(con_boveda) > 1:
            difs.append(Diferencia("nombre_con_boveda", (plantilla,), tuple(sorted(con_boveda))))
    return {
        "use_ner": use_ner,
        "genero": {"pares": len(FRASES_GENERO), "distintos": sum(d.tipo == "genero" for d in difs)},
        "nombre": {"plantillas": len(FRASES_NOMBRE), "distintas": sum(d.tipo == "nombre" for d in difs)},
        "nombre_con_boveda": {
            "plantillas": len(FRASES_NOMBRE),
            "distintas": sum(d.tipo == "nombre_con_boveda" for d in difs),
        },
        "diferencias": [asdict(d) for d in difs],
    }


def main() -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    print(json.dumps(medir(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
