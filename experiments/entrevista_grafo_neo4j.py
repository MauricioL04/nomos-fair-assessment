"""Entrevista A4 cruzada con el grafo cargado en Neo4j (artículo v8, Tabla 8). 0 USD, sin LLM real.

1. Carga data/graph/ en Neo4j con `nomos.graph.loader` y cuenta nodos y relaciones en la base;
   los compara con los CSV.
2. Corre las 15 sesiones simuladas de B2 (EJ-001..EJ-003 × 5 personas) con el LLM falso de la
   demo y los guiones fijos, como la corrida del 25/11 (`runs/sessions/neo-*.json`).
3. Cuenta las preguntas del guion de A4 (sin las de integridad, que citan un bloque del código y
   no un nodo) y cuántas tienen su `question_node_id` como nodo Pregunta en Neo4j.

Ojo: A4 recorre el grafo desde los CSV, no desde Neo4j; aquí Neo4j solo se carga y se cruza.

    docker compose up -d neo4j
    NEO4J_PASSWORD=... PYTHONPATH=src python experiments/entrevista_grafo_neo4j.py
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nomos.datasets.b1 import SEMILLA as SEMILLA_B1
from nomos.datasets.b1 import generar_b1
from nomos.graph.loader import apply_schema, load, read_nodes, read_relationships
from nomos.integridad import PREFIJO_INTEGRIDAD, SEMILLA_INTEGRIDAD
from nomos.simulation.personas import PERSONAS
from nomos.simulation.runner import simular_sesion

SALIDA = "data/results/entrevista_neo4j_20261127/entrevista_neo4j.json"
EJERCICIOS = ("EJ-001", "EJ-002", "EJ-003")


def guiones() -> dict[str, list[str]]:
    """`question_node_id` de cada turno del entrevistador, por sesión (LLM falso, determinista)."""
    from nomos.orchestrator.demo import FakeLLM

    cvs = generar_b1()
    out: dict[str, list[str]] = {}
    with tempfile.TemporaryDirectory() as tmp:
        for ej in EJERCICIOS:
            for pid, persona in PERSONAS.items():
                sid = f"neo-{ej}-{pid}"
                simular_sesion(
                    persona, ej, session_id=sid, cv=cvs[(len(out) * 13) % len(cvs)].texto,
                    llm=FakeLLM(), models=dict.fromkeys(("anonymizer", "assistant", "judge"), "falso"),
                    use_docker=False, use_ner=False, runs_dir=Path(tmp),
                )
                registro = json.loads((Path(tmp) / "sessions" / f"{sid}.json").read_text(encoding="utf-8"))
                out[sid] = [t["question_node_id"] for t in registro["transcripcion"]
                            if t["speaker"] == "interviewer"]
    return out


def contar(guiones: dict[str, list[str]], preguntas_grafo: set[str]) -> dict:
    """Preguntas del guion (sin integridad) y cuántas son un nodo Pregunta del grafo."""
    turnos = [q for qs in guiones.values() for q in qs]
    preguntas = [q for q in turnos if not (q or "").startswith(f"{PREFIJO_INTEGRIDAD}:")]
    trazadas = [q for q in preguntas if q in preguntas_grafo]
    return {
        "sesiones": len(guiones),
        "turnos_entrevistador": len(turnos),
        "turnos_integridad_excluidos": len(turnos) - len(preguntas),
        "preguntas": len(preguntas),
        "trazadas": len(trazadas),
        "nodos_distintos": sorted(set(trazadas)),
        "sin_nodo": sorted({str(q) for q in preguntas if q not in preguntas_grafo}),
        "por_sesion": guiones,
    }


def neo4j_cargado() -> tuple[dict, set[str]]:
    from neo4j import GraphDatabase

    from nomos.config import Settings

    s = Settings()
    if not s.neo4j_password:
        sys.exit("Falta NEO4J_PASSWORD (la misma del docker compose)")
    with GraphDatabase.driver(s.neo4j_uri, auth=(s.neo4j_user, s.neo4j_password)) as drv:
        apply_schema(drv)
        load(drv)
        with drv.session() as ses:
            version = ses.run("CALL dbms.components() YIELD versions, edition "
                              "RETURN versions[0] AS v, edition AS e").single()
            nodos = ses.run("MATCH (n) RETURN count(n) AS n").single()["n"]
            rels = ses.run("MATCH ()-[r]->() RETURN count(r) AS n").single()["n"]
            por_etiqueta = {r["l"]: r["n"] for r in ses.run(
                "MATCH (n) UNWIND labels(n) AS l RETURN l, count(*) AS n ORDER BY l")}
            preguntas = {r["id"] for r in ses.run("MATCH (q:Pregunta) RETURN q.id AS id")}
    csv_nodos = {k: len(v) for k, v in read_nodes().items()}
    csv_rels = len(read_relationships())
    info = {
        "version": f"Neo4j {version['v']} {version['e']}",
        "nodos": nodos, "relaciones": rels, "por_etiqueta": por_etiqueta,
        "csv_nodos": sum(csv_nodos.values()), "csv_relaciones": csv_rels, "csv_por_etiqueta": csv_nodos,
        "coincide_con_csv": (nodos, rels, por_etiqueta) == (sum(csv_nodos.values()), csv_rels, csv_nodos),
    }
    return info, preguntas


def main() -> None:
    neo, preguntas = neo4j_cargado()
    conteo = contar(guiones(), preguntas)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                            capture_output=True, text=True, check=True).stdout.strip()
    sucio = bool(subprocess.run(["git", "status", "--porcelain", "src", "data/graph"], cwd=ROOT,
                                capture_output=True, text=True, check=True).stdout.strip())
    resultado = {
        "fecha": datetime.now(ZoneInfo("America/Lima")).isoformat(timespec="seconds"),
        "commit": commit, "src_o_grafo_con_cambios_sin_commit": sucio,
        "modo": "LLM falso (FakeLLM de la demo) y guiones fijos de B2; sin LLM real, sin sandbox "
                "Docker, sin NER; USD 0",
        "semillas": {"b1_cvs": SEMILLA_B1, "integridad": SEMILLA_INTEGRIDAD},
        "nota": "A4 recorre el grafo desde data/graph/*.csv; Neo4j se carga y se cruza "
                "(cada question_node_id contra los nodos Pregunta de la base).",
        "neo4j": neo, "entrevista": conteo,
    }
    salida = ROOT / SALIDA
    salida.parent.mkdir(parents=True, exist_ok=True)
    # LF en todo sistema: la huella de MANIFEST.csv se calcula sobre este contenido.
    salida.write_text(json.dumps(resultado, ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8", newline="\n")
    print(f"Neo4j: {neo['nodos']} nodos, {neo['relaciones']} relaciones; "
          f"coincide con CSV: {neo['coincide_con_csv']}")
    print(f"Entrevista: {conteo['trazadas']}/{conteo['preguntas']} preguntas con nodo, "
          f"{len(conteo['nodos_distintos'])} nodos distintos ({conteo['sesiones']} sesiones)")
    print(f"Resultado: {salida}")


if __name__ == "__main__":
    main()
