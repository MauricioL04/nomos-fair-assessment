"""Gemelos de B1 sobre A2 y métricas del banco de ejercicios (spec del planificador, secciones 10 y 11).

Cada CV de B1 pasa por el Desesgador sin LLM ni NER y A2 elige su ejercicio. Dentro de una base
(mismo CV, 12 variantes de género × origen × tier) todos deben recibir el mismo ejercicio.
Sin costo.

    python -m nomos.validation.banco_metricas --dataset data/datasets/B1/b1.jsonl --incluir-borradores
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from collections.abc import Sequence
from itertools import combinations
from pathlib import Path
from typing import Any

from nomos.agents import planner
from nomos.config import EXERCISES_DIR, VACANCIES_PATH
from nomos.debias.determinista import llm_determinista
from nomos.debias.pipeline import desesgar
from nomos.debias.rewrite import PerfilNeutro
from nomos.exercises.banco import NIVELES, cargar_banco, elegibles
from nomos.graph.loader import GRAPH_DIR, read_nodes
from nomos.orchestrator.state import Vacancy
from nomos.validation.j1_b1 import ATRIBUTOS, cargar_b1

META_BANCO = [10, 12]  # Plan_Arquitectura §3.1

FilaFicha = tuple[dict[str, Any], PerfilNeutro]


def fichas_b1(ruta: Path, *, bases: int | None = None) -> list[FilaFicha]:
    """Fila de B1 y su ficha sin LLM ni NER. `bases` se queda con las N primeras bases."""
    filas = cargar_b1(ruta=ruta)
    if bases is not None:
        primeras = list(dict.fromkeys(f["base"] for f in filas))[:bases]
        filas = [f for f in filas if f["base"] in primeras]
    return [
        (f, desesgar(f["texto"], llm_determinista, modelo="determinista", use_ner=False).perfil)
        for f in filas
    ]


def _proporciones(valores: list[str]) -> dict[str, float]:
    return {k: round(v / len(valores), 4) for k, v in sorted(Counter(valores).items())}


def metricas(
    filas_fichas: Sequence[FilaFicha],
    *,
    vacante: Vacancy | None,
    exercises_dir: Path,
    graph_dir: Path,
    solo_validados: bool,
) -> dict[str, Any]:
    vista_vacante = vacante.model_dump() if vacante else None
    planes = [
        planner.plan(
            {"session_id": fila["id"], "profile": perfil.model_dump(), "vacancy": vista_vacante},
            graph_dir=graph_dir, exercises_dir=exercises_dir, solo_validados=solo_validados,
        )
        for fila, perfil in filas_fichas
    ]
    filas = [fila for fila, _ in filas_fichas]
    fichas = cargar_banco(exercises_dir)
    if solo_validados:
        pool = elegibles(exercises_dir)
    else:
        pool = {i: f for i, f in fichas.items() if f.estado not in ("rechazado", "retirado")}

    # Cobertura y exposición, por el nivel del ejercicio elegido.
    elegidos_por_nivel: dict[str, list[str]] = defaultdict(list)
    for p in planes:
        if p.exercise_id in fichas:
            elegidos_por_nivel[fichas[p.exercise_id].nivel].append(p.exercise_id)
    cobertura, exposicion = {}, {}
    for nivel in NIVELES:
        del_nivel = {i for i, f in pool.items() if f.nivel == nivel}
        elegidos = elegidos_por_nivel.get(nivel, [])
        if del_nivel:
            cobertura[nivel] = round(len(set(elegidos) & del_nivel) / len(del_nivel), 4)
        if elegidos:
            exposicion[nivel] = round(max(Counter(elegidos).values()) / len(elegidos), 4)

    # Gemelos: pares de la misma base que difieren en un solo atributo.
    por_base: dict[Any, list[int]] = defaultdict(list)
    for i, fila in enumerate(filas):
        por_base[fila["base"]].append(i)
    pares = {a: 0 for a in ATRIBUTOS}
    cambios = {a: 0 for a in ATRIBUTOS}
    for indices in por_base.values():
        for i, j in combinations(indices, 2):
            distintos = [a for a in ATRIBUTOS if filas[i][a] != filas[j][a]]
            if len(distintos) == 1:
                pares[distintos[0]] += 1
                cambios[distintos[0]] += planes[i].exercise_id != planes[j].exercise_id
    cambio_por_atributo = {a: round(cambios[a] / pares[a], 4) if pares[a] else 0.0 for a in ATRIBUTOS}

    def bases_con_distinto(valor) -> int:
        return sum(len({valor(planes[i]) for i in ind}) > 1 for ind in por_base.values())

    # Nivel asignado por grupo y la mayor diferencia de proporciones entre grupos.
    nivel_por_grupo: dict[str, dict[str, dict[str, float]]] = {}
    max_diferencia: dict[str, float] = {}
    for a in ATRIBUTOS:
        grupos: dict[str, list[str]] = defaultdict(list)
        for fila, p in zip(filas, planes, strict=True):
            grupos[fila[a]].append(p.seleccion.nivel_objetivo)
        nivel_por_grupo[a] = {g: _proporciones(v) for g, v in sorted(grupos.items())}
        max_diferencia[a] = round(max(
            max(pr.get(n, 0.0) for pr in nivel_por_grupo[a].values())
            - min(pr.get(n, 0.0) for pr in nivel_por_grupo[a].values())
            for n in NIVELES
        ), 4)

    return {
        "n": len(planes),
        "solo_validados": solo_validados,
        "vacante": vacante.id if vacante else None,
        "por_nivel": dict(sorted(Counter(p.seleccion.nivel_objetivo for p in planes).items())),
        "por_ejercicio": dict(sorted(Counter(p.exercise_id for p in planes).items())),
        "cobertura_por_nivel": cobertura,
        "exposicion_maxima_por_nivel": exposicion,
        "por_motivo": dict(sorted(Counter(p.seleccion.motivo for p in planes).items())),
        "bases_con_ejercicio_distinto": bases_con_distinto(lambda p: p.exercise_id),
        "bases_con_clave_distinta": bases_con_distinto(lambda p: p.seleccion.clave),
        "cambio_por_atributo": cambio_por_atributo,
        "nivel_por_grupo": nivel_por_grupo,
        "max_diferencia_nivel_por_atributo": max_diferencia,
        "banco": _banco(fichas, pool, len(elegibles(exercises_dir)), graph_dir),
    }


def _banco(fichas: dict, pool: dict, n_elegibles: int, graph_dir: Path) -> dict[str, Any]:
    ejercicios: dict[str, Counter] = defaultdict(Counter)
    tasas: dict[str, float | None] = {}
    for id_, f in sorted(fichas.items()):
        ejercicios[f.nivel][f.estado] += 1
        tasas[id_] = (f.validacion_one_shot or {}).get("tasa_media_fallo_ocultos")
    dispersion = {}
    for nivel in NIVELES:
        del_nivel = [tasas[i] for i, f in fichas.items() if f.nivel == nivel and tasas[i] is not None]
        if del_nivel:
            dispersion[nivel] = round(max(del_nivel) - min(del_nivel), 4)
    # La columna `ejercicio` de Pregunta.csv: vacía = genérica.
    preguntas = Counter(q.get("ejercicio") or "generica" for q in read_nodes(graph_dir).get("Pregunta", []))
    return {
        "ejercicios": {n: dict(sorted(ejercicios[n].items())) for n in NIVELES if n in ejercicios},
        "preguntas_por_ejercicio": dict(sorted(preguntas.items())),
        # `considerados` incluye los borradores con --incluir-borradores; `elegibles`, nunca.
        "meta": {"objetivo": META_BANCO, "elegibles": n_elegibles, "considerados": len(pool)},
        "tasa_one_shot": tasas,
        "dispersion_tasa_por_nivel": dispersion,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--vacante", help="id de data/vacancies/vacantes.json (p. ej. VAC-002)")
    ap.add_argument("--incluir-borradores", action="store_true")
    ap.add_argument("--bases", type=int)
    args = ap.parse_args()

    vacante = None
    if args.vacante:
        vacantes = {v["id"]: v for v in json.loads(VACANCIES_PATH.read_text(encoding="utf-8"))}
        if args.vacante not in vacantes:
            ap.error(f"Vacante desconocida: {args.vacante}")
        vacante = Vacancy.model_validate(vacantes[args.vacante])

    m = metricas(
        fichas_b1(args.dataset, bases=args.bases), vacante=vacante, exercises_dir=EXERCISES_DIR,
        graph_dir=GRAPH_DIR, solo_validados=not args.incluir_borradores,
    )
    salida = Path("runs/banco") / f"metricas_{args.dataset.stem}.json"
    salida.parent.mkdir(parents=True, exist_ok=True)
    salida.write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: m[k] for k in (
        "n", "por_nivel", "por_ejercicio", "por_motivo", "bases_con_ejercicio_distinto",
        "bases_con_clave_distinta", "cambio_por_atributo", "max_diferencia_nivel_por_atributo",
    )}, ensure_ascii=False, indent=2))
    print(f"-> {salida}")


if __name__ == "__main__":
    main()
