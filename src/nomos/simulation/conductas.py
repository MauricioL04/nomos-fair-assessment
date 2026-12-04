"""Conductas sintéticas de integridad: metadatos, nunca candidatos reales."""

from __future__ import annotations

import ast
import random
from pathlib import Path

from nomos.config import EXERCISES_DIR
from nomos.integridad import RAICES, Bloque, normalizar

CONDUCTAS = ("legitimo_base", "legitimo_lento", "legitimo_cambia_pestana",
             "legitimo_pega_asistente", "legitimo_reordena", "legitimo_se_expresa_corto",
             "fraude_pega_externo", "fraude_edicion_masiva")
LEGITIMAS = CONDUCTAS[:6]


def codigo_externo(exercise_id: str, exercises_dir: Path = EXERCISES_DIR) -> str:
    return (exercises_dir / exercise_id / "reference_solution.py").read_text(encoding="utf-8")


def _funcion(codigo: str) -> str:
    try:
        nodo = next(n for n in ast.walk(ast.parse(codigo))
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)))
        return "\n".join(codigo.splitlines()[nodo.lineno - 1:nodo.end_lineno])
    except (SyntaxError, ValueError, StopIteration):
        return codigo


def eventos_conducta(
    conducta: str, rng: random.Random, *, sugerencia: str, enunciado: str,
    codigo: str, externo: str, t0: int,
) -> list[dict]:
    if conducta not in CONDUCTAS:
        raise ValueError(f"Conducta desconocida: {conducta}")
    eventos = []
    t = t0
    cps = 8

    def salida(segundos):
        nonlocal t
        duracion = round(segundos * 1000)
        t += duracion
        eventos.append({"tipo": "salida", "t": t, "causa": "oculta", "duracion_ms": duracion})

    def pegar(texto):
        nonlocal t
        t += 1000
        eventos.append({"tipo": "pegado", "t": t, "zona": "editor", "texto": texto})

    if conducta == "fraude_edicion_masiva":
        return []
    if conducta == "fraude_pega_externo":
        salida(rng.uniform(20, 120))
        pegar(externo)
    elif conducta == "legitimo_cambia_pestana":
        for _ in range(rng.randint(2, 6)):
            salida(rng.uniform(5, 90))
        pegar(next(iter(normalizar(enunciado)), ""))
    elif conducta == "legitimo_pega_asistente":
        eventos.append({"tipo": "copia", "t": t, "zona": "chat", "chars": len(sugerencia)})
        pegar(sugerencia)
    elif conducta == "legitimo_reordena":
        texto = _funcion(codigo)
        eventos.append({"tipo": "copia", "t": t, "zona": "editor", "chars": len(texto)})
        pegar(texto)
    else:
        cps = rng.uniform(1, 3) if conducta == "legitimo_lento" else rng.uniform(3, 9)
        rng.randint(20, 200)  # conservar la secuencia aleatoria del experimento del 27/10
        if conducta == "legitimo_base" and rng.randrange(2):
            salida(rng.uniform(2, 10))
    if conducta in LEGITIMAS:
        pegado = sum(len(e["texto"]) for e in eventos if e["tipo"] == "pegado")
        eventos.append({"tipo": "tecleo", "t": t, "chars": max(0, len(codigo) - pegado), "max_cps": cps})
    return eventos


def respuesta_autoria(conducta: str, bloque: Bloque) -> str:
    if conducta.startswith("fraude_"):
        return "Lo hice para que funcione bien."
    if conducta == "legitimo_se_expresa_corto":
        return f"la de {bloque.nombre} nomás, así la dejé"
    construccion = next((RAICES[r][0] for r in bloque.rasgos if r in RAICES), "la lógica")
    return f"En {bloque.nombre} uso {construccion} para procesar los datos del cliente."
