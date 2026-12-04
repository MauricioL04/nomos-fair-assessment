"""Entrevista A4 frente al grafo (artículo v8, Tabla 8): 69/69 preguntas con nodo, 22 distintos.

Recalcula sin Docker ni Neo4j las 15 sesiones simuladas (LLM falso) y las cruza con los nodos
Pregunta de los CSV. Si cambia el guion de A4, el grafo o las personas B2, falla. Tarda ~60 s.

Los conteos de Neo4j (278 nodos, 346 relaciones, `coincide_con_csv`) aquí solo se leen del JSON
guardado; se recalculan únicamente corriendo experiments/entrevista_grafo_neo4j.py con Docker.
"""

import json
from pathlib import Path

from experiments import entrevista_grafo_neo4j as eg
from nomos.graph.loader import read_nodes, read_relationships

RESULTADO = Path(__file__).resolve().parents[1] / eg.SALIDA


def test_csv_del_grafo_278_nodos_346_relaciones():
    assert sum(len(v) for v in read_nodes().values()) == 278
    assert len(read_relationships()) == 346


def test_guion_a4_69_de_69_con_22_nodos_y_coincide_con_el_json():
    preguntas = {q["id"] for q in read_nodes()["Pregunta"]}
    conteo = eg.contar(eg.guiones(), preguntas)
    assert (conteo["sesiones"], conteo["preguntas"], conteo["trazadas"]) == (15, 69, 69)
    assert len(conteo["nodos_distintos"]) == 22
    guardado = json.loads(RESULTADO.read_text(encoding="utf-8"))
    assert guardado["entrevista"] == conteo
    assert guardado["neo4j"]["coincide_con_csv"] is True
    assert (guardado["neo4j"]["nodos"], guardado["neo4j"]["relaciones"]) == (278, 346)
