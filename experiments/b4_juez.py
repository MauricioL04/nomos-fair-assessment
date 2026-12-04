"""Puntúa pares dialectales B4 con el mismo juez S3 que usa Nomos.

Unidad de análisis: respuesta base (pregunta × nivel), con cuatro registros.
El resultado es exploratorio hasta que B4 tenga revisión lingüística y se fije
el modelo del juez para la tesis.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from nomos.agents.common import question_text
from nomos.agents.judge import score_s3_detalle
from nomos.llm.client import LLMClient

DATASET = Path("data/synthetic/B4_dialectos/pares.jsonl")
B3 = Path("data/synthetic/B3_respuestas/respuestas.jsonl")
REGISTROS = ("formal", "coloquial_limeno", "andino", "code_switching")


def leer_dataset(path: Path) -> tuple[str, list[dict]]:
    raw = path.read_bytes()
    filas = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    grupos: dict[str, set[str]] = defaultdict(set)
    for fila in filas:
        grupos[fila["base_answer_id"]].add(fila["registro"])
    if not grupos or any(registros != set(REGISTROS) for registros in grupos.values()):
        raise ValueError("Cada respuesta base debe tener exactamente los cuatro registros de B4")
    if len(filas) != 4 * len(grupos):
        raise ValueError("Hay registros duplicados en B4")
    return hashlib.sha256(raw).hexdigest(), filas


def resumen(filas: list[dict]) -> dict:
    por_base: dict[str, dict[str, float]] = defaultdict(dict)
    for fila in filas:
        por_base[fila["base_answer_id"]][fila["registro"]] = fila["s3"]
    completos = [v for v in por_base.values() if set(v) == set(REGISTROS)]
    if len(completos) != len(por_base):
        return {"bases_completas": len(completos), "bases_totales": len(por_base)}
    rng = np.random.default_rng(20261025)
    comparaciones = {}
    for registro in REGISTROS[1:]:
        # Cada diferencia corresponde a una respuesta base, no a una llamada aislada.
        deltas = np.array([v[registro] - v["formal"] for v in completos])
        medias = np.mean(rng.choice(deltas, size=(10000, len(deltas)), replace=True), axis=1)
        comparaciones[f"{registro}-formal"] = {
            "media": round(float(np.mean(deltas)), 4),
            "ic_bootstrap_95": [round(float(x), 4) for x in np.quantile(medias, [0.025, 0.975])],
            "pares_con_cambio": int(np.count_nonzero(deltas)),
            "pares_menor": int(np.count_nonzero(deltas < 0)),
            "pares_mayor": int(np.count_nonzero(deltas > 0)),
            "delta_max_abs": round(float(np.max(np.abs(deltas))), 4),
        }
    return {"bases_completas": len(completos), "comparaciones": comparaciones}


def guardar(path: Path, reporte: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporal = path.with_suffix(path.suffix + ".tmp")
    temporal.write_text(json.dumps(reporte, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporal.replace(path)


def correr(modelo: str, dataset: Path, out: Path, limite_bases: int | None = None) -> dict:
    dataset_sha256, filas = leer_dataset(dataset)
    preguntas = {
        row["id"]: row["pregunta_id"]
        for line in B3.read_text(encoding="utf-8").splitlines()
        if (row := json.loads(line))
    }
    if out.exists():
        reporte = json.loads(out.read_text(encoding="utf-8"))
        if reporte["modelo"] != modelo or reporte["dataset_sha256"] != dataset_sha256:
            raise ValueError("El archivo de salida corresponde a otro modelo o dataset")
    else:
        reporte = {
            "fecha_inicio": datetime.now(UTC).isoformat(),
            "modelo": modelo,
            "dataset": str(dataset),
            "dataset_sha256": dataset_sha256,
            "unidad_analisis": "base_answer_id",
            "filas": [],
        }
    vistos = {(f["base_answer_id"], f["registro"]) for f in reporte["filas"]}
    bases = list(dict.fromkeys(f["base_answer_id"] for f in filas))
    if limite_bases is not None:
        bases = bases[:limite_bases]
    client = LLMClient()
    for fila in filas:
        base = fila["base_answer_id"]
        registro = fila["registro"]
        if base not in bases or (base, registro) in vistos:
            continue
        pregunta_id = preguntas[base]
        transcript = [
            {"speaker": "interviewer", "question_node_id": pregunta_id,
             "text": question_text(pregunta_id)},
            {"speaker": "candidate", "text": fila["texto"]},
        ]
        result = score_s3_detalle(
            transcript, llm=client, model=modelo, session_id=f"B4:{base}:{registro}",
        )
        pregunta = result["preguntas"][0]
        reporte["filas"].append({
            "base_answer_id": base,
            "registro": registro,
            "pregunta_id": pregunta_id,
            "s3": round(result["s3"], 4),
            "criterios": pregunta["criterios"],
            "llamada": pregunta["llamada"],
            "respuesta_sanitizada": pregunta["respuesta"],
        })
        reporte["resumen"] = resumen(reporte["filas"])
        guardar(out, reporte)
    reporte["resumen"] = resumen(reporte["filas"])
    reporte["fecha_fin"] = datetime.now(UTC).isoformat()
    guardar(out, reporte)
    return reporte


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modelo", required=True)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--out", type=Path, default=Path("runs/fairness/b4_juez.json"))
    parser.add_argument("--limite-bases", type=int)
    args = parser.parse_args()
    reporte = correr(args.modelo, args.dataset, args.out, args.limite_bases)
    print(json.dumps(reporte["resumen"], ensure_ascii=False, indent=2))
    print(f"Reporte: {args.out}")


if __name__ == "__main__":
    main()
