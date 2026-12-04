"""Carga del grafo de conocimiento desde data/graph/ a Neo4j.

- data/graph/nodes/<Etiqueta>.csv: una fila por nodo; columna `id` obligatoria,
  el resto son propiedades.
- data/graph/relationships.csv: from_label, from_id, type, to_label, to_id.

Ejecutar con: python -m nomos.graph.loader
"""

from __future__ import annotations

import csv
from pathlib import Path

from neo4j import Driver, GraphDatabase

from nomos.config import Settings

GRAPH_DIR = Path(__file__).resolve().parents[3] / "data" / "graph"
SCHEMA_FILE = Path(__file__).with_name("schema.cypher")

# Neo4j no permite parametrizar etiquetas ni tipos de relación: se validan contra listas cerradas.
LABELS = {
    "Concepto", "HabilidadESCO", "ErrorTipico", "PatronFalloIA",
    "Ejercicio", "Pregunta", "AnclaRubrica", "Vacante",
}
RELATIONSHIP_TYPES = {
    "REQUIERE", "PRERREQUISITO_DE", "TIENE_ERROR_TIPICO", "TIENE_TRAMPA",
    "SONDEA", "REPREGUNTA", "TIENE_ANCLA", "MAPEA_A", "EXIGE",
}


def read_nodes(graph_dir: Path = GRAPH_DIR) -> dict[str, list[dict[str, str]]]:
    nodes = {}
    for path in sorted((graph_dir / "nodes").glob("*.csv")):
        label = path.stem
        if label not in LABELS:
            raise ValueError(f"Etiqueta desconocida: {label}")
        with path.open(encoding="utf-8", newline="") as f:
            nodes[label] = list(csv.DictReader(f))
    return nodes


def read_relationships(graph_dir: Path = GRAPH_DIR) -> list[dict[str, str]]:
    with (graph_dir / "relationships.csv").open(encoding="utf-8", newline="") as f:
        rels = list(csv.DictReader(f))
    for rel in rels:
        if rel["type"] not in RELATIONSHIP_TYPES:
            raise ValueError(f"Tipo de relación desconocido: {rel['type']}")
        for side in ("from_label", "to_label"):
            if rel[side] not in LABELS:
                raise ValueError(f"Etiqueta desconocida en relación: {rel[side]}")
    return rels


def schema_statements() -> list[str]:
    """Sentencias del esquema. Los comentarios se quitan antes de separar por ';'."""
    lines = SCHEMA_FILE.read_text(encoding="utf-8").splitlines()
    code = "\n".join(ln for ln in lines if not ln.strip().startswith("//"))
    return [s.strip() for s in code.split(";") if s.strip()]


def apply_schema(driver: Driver) -> None:
    with driver.session() as session:
        for statement in schema_statements():
            session.run(statement)


def load(driver: Driver, graph_dir: Path = GRAPH_DIR) -> None:
    nodes = read_nodes(graph_dir)
    rels = read_relationships(graph_dir)
    with driver.session() as session:
        for label, rows in nodes.items():
            session.run(
                f"UNWIND $rows AS row MERGE (n:{label} {{id: row.id}}) SET n += row",
                rows=rows,
            )
        groups = {(r["from_label"], r["type"], r["to_label"]) for r in rels}
        for from_label, rel_type, to_label in sorted(groups):
            batch = [
                r for r in rels
                if (r["from_label"], r["type"], r["to_label"]) == (from_label, rel_type, to_label)
            ]
            result = session.run(
                f"UNWIND $rows AS row "
                f"MATCH (a:{from_label} {{id: row.from_id}}), (b:{to_label} {{id: row.to_id}}) "
                f"MERGE (a)-[:{rel_type}]->(b) RETURN count(*) AS n",
                rows=batch,
            )
            created = result.single()["n"]
            if created != len(batch):
                raise ValueError(
                    f"{from_label}-{rel_type}->{to_label}: {len(batch) - created} relaciones "
                    "apuntan a nodos que no existen"
                )


if __name__ == "__main__":
    settings = Settings()
    with GraphDatabase.driver(settings.neo4j_uri, auth=(settings.neo4j_user, settings.neo4j_password)) as drv:
        apply_schema(drv)
        load(drv)
    print("Grafo cargado.")
