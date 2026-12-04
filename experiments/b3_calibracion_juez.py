"""Calibración B3 del juez S3, reanudable y con confirmación de costo previa.

Sin --confirmo-costo solo muestra la estimación local. Las tarifas por millón
son supuestos configurables (1 USD entrada, 5 USD salida), no precios verificados.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from nomos.agents.common import anchors_for_question, question_text
from nomos.agents.judge import GENERIC_ANCHORS, S3_SYSTEM, score_s3_detalle
from nomos.llm.client import LLMClient
from nomos.validation.agreement import icc_2_1, quadratic_weighted_kappa

DATASET = Path("data/synthetic/B3_respuestas/respuestas.jsonl")


def leer_dataset(path: Path) -> tuple[str, list[dict]]:
    raw = path.read_bytes()
    filas = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    if not filas or len({f["id"] for f in filas}) != len(filas):
        raise ValueError("B3 debe contener respuestas con identificadores únicos")
    for f in filas:
        if (type(f["nivel"]) is not int or not 0 <= f["nivel"] <= 3
                or not isinstance(f["texto"], str) or not f["texto"].strip()):
            raise ValueError("B3 requiere nivel entero 0–3 y texto no vacío")
        # Verifica las preguntas antes de crear el cliente o empezar la corrida.
        question_text(f["pregunta_id"])
    return hashlib.sha256(raw).hexdigest(), filas


def resumen(
    filas: list[dict], *, fallos: list[dict] | None = None,
    n_boot: int = 10000, seed: int = 20261026,
) -> dict:
    """IC principal por pregunta completa; por respuesta solo como sensibilidad."""
    if n_boot < 1:
        raise ValueError("n_boot debe ser positivo")
    metadata = {
        "fallos_juez": len(fallos or []), "n_boot": n_boot, "seed": seed,
        "ic_metodo": "percentil 95 %, remuestreo de pregunta_id con todas sus respuestas y "
        "multiplicidad; sensibilidad por respuesta; ambos condicionados a QWK definido",
    }
    if not filas:
        return {**metadata, "n": 0, "n_preguntas": 0, "qwk": None, "icc_2_1": None, "exactitud": None,
                "exactitud_mas_menos_1": None, "matriz_confusion": [[0]*4 for _ in range(4)],
                "qwk_ic95": [None, None], "bootstrap_validas": 0, "bootstrap_indefinidas": 0,
                "qwk_ic95_por_respuesta": [None, None], "bootstrap_por_respuesta_validas": 0,
                "bootstrap_por_respuesta_indefinidas": 0}
    a = np.array([f["nivel_previsto"] for f in filas])
    b = np.array([f["nivel_juez"] for f in filas])
    qwk = quadratic_weighted_kappa(a, b)
    confusion = np.zeros((4, 4), dtype=int)
    np.add.at(confusion, (a, b), 1)
    preguntas = np.array([f["pregunta_id"] for f in filas])
    grupos = [np.flatnonzero(preguntas == p) for p in np.unique(preguntas)]

    def bootstrap(*, por_pregunta: bool) -> tuple[list, int]:
        rng = np.random.default_rng(seed)
        kappas = []
        for _ in range(n_boot):
            idx = (np.concatenate([grupos[i] for i in rng.integers(len(grupos), size=len(grupos))])
                   if por_pregunta else rng.integers(len(filas), size=len(filas)))
            k = quadratic_weighted_kappa(a[idx], b[idx])
            if k is not None:
                kappas.append(k)
        ci = [float(x) for x in np.quantile(kappas, [0.025, 0.975])] if kappas else [None, None]
        return ci, len(kappas)

    ci, validas = bootstrap(por_pregunta=True)
    ci_respuesta, validas_respuesta = bootstrap(por_pregunta=False)
    return {
        **metadata, "n": len(filas), "n_preguntas": len(grupos), "qwk": qwk,
        "icc_2_1": icc_2_1(a, [f["nivel_juez_continuo"] for f in filas]),
        "exactitud": float(np.mean(a == b)),
        "exactitud_mas_menos_1": float(np.mean(np.abs(a - b) <= 1)),
        "matriz_confusion": confusion.tolist(),
        "matriz_orientacion": "filas: nivel previsto; columnas: nivel juez; orden 0,1,2,3",
        "qwk_ic95": ci, "bootstrap_validas": validas, "bootstrap_indefinidas": n_boot - validas,
        "qwk_ic95_por_respuesta": ci_respuesta,
        "bootstrap_por_respuesta_validas": validas_respuesta,
        "bootstrap_por_respuesta_indefinidas": n_boot - validas_respuesta,
    }


def guardar(path: Path, reporte: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporal = path.with_suffix(path.suffix + ".tmp")
    temporal.write_text(json.dumps(reporte, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                        encoding="utf-8")
    temporal.replace(path)


def estimar_costo(filas: list[dict], entrada: float, salida: float) -> dict:
    if not all(math.isfinite(x) and x >= 0 for x in (entrada, salida)):
        raise ValueError("Las tarifas deben ser finitas y no negativas")
    tokens = 0
    for f in filas:
        user = json.dumps({"pregunta": question_text(f["pregunta_id"]), "respuesta": f["texto"],
                           "anclas": anchors_for_question(f["pregunta_id"]) or GENERIC_ANCHORS},
                          ensure_ascii=False)
        tokens += math.ceil(len((S3_SYSTEM + user).encode("utf-8")) / 3) + 32
    tokens_salida = 512 * len(filas)
    return {"llamadas_pendientes": len(filas), "tokens_entrada_estimados": tokens,
            "tokens_salida_estimados": tokens_salida,
            "usd_entrada_millon": entrada, "usd_salida_millon": salida,
            "usd_estimados": (tokens * entrada + tokens_salida * salida) / 1_000_000,
            "supuestos": "tarifas configurables no verificadas; entrada bytes UTF-8/3 + 32; "
            "salida 512 tokens/respuesta; ignora caché y reintentos; no es un tope de gasto"}


def correr(
    modelo: str, dataset: Path, out: Path, *, confirmo_costo: bool = False,
    limite_respuestas: int | None = None, n_boot: int = 10000,
    usd_entrada_millon: float = 1.0, usd_salida_millon: float = 5.0,
) -> dict:
    if not modelo or n_boot < 1 or (limite_respuestas is not None and limite_respuestas < 1):
        raise ValueError("Modelo, réplicas o límite inválidos")
    dataset_sha256, filas = leer_dataset(dataset)
    if out.exists():
        reporte = json.loads(out.read_text(encoding="utf-8"))
        if reporte["modelo"] != modelo or reporte["dataset_sha256"] != dataset_sha256:
            raise ValueError("El archivo de salida corresponde a otro modelo o dataset")
    else:
        reporte = {"fecha_inicio": datetime.now(UTC).isoformat(), "modelo": modelo,
                   "dataset": str(dataset), "dataset_sha256": dataset_sha256,
                   "unidad_analisis": "pregunta_id", "filas": [],
                   "nivel_juez_regla": "media de niveles de criterios, redondeada al entero "
                   "más próximo con empate hacia arriba; ICC usa media sin redondear"}
    reporte["unidad_analisis"] = "pregunta_id"
    reporte.setdefault("fallos", [])
    vistos = {f["id"] for f in reporte["filas"]}
    if len(vistos) != len(reporte["filas"]) or not vistos <= {f["id"] for f in filas}:
        raise ValueError("La salida contiene respuestas duplicadas o desconocidas")
    objetivo = filas if limite_respuestas is None else filas[:limite_respuestas]
    pendientes = [f for f in objetivo if f["id"] not in vistos]
    estimacion = estimar_costo(pendientes, usd_entrada_millon, usd_salida_millon)
    print("Estimación de costo (pendientes): " + json.dumps(estimacion, ensure_ascii=False))
    if pendientes and not confirmo_costo:
        raise ValueError("Se requiere --confirmo-costo antes de llamar a la API")
    reporte["estimacion_ultima_ejecucion"] = estimacion
    # No crea cliente si todo está calificado; permite recalcular métricas sin red.
    client = LLMClient() if pendientes else None
    for fila in pendientes:
        transcript = [
            {"speaker": "interviewer", "question_node_id": fila["pregunta_id"],
             "text": question_text(fila["pregunta_id"])},
            {"speaker": "candidate", "text": fila["texto"]},
        ]
        try:
            result = score_s3_detalle(transcript, llm=client, model=modelo,
                                      session_id=f"B3:{fila['id']}")
            pregunta = result["preguntas"][0]
            niveles = [c["nivel"] for c in pregunta["criterios"].values()]
            if not niveles or any(type(n) is not int or not 0 <= n <= 3 for n in niveles):
                raise ValueError("El juez devolvió criterios sin niveles válidos 0–3")
            continuo = sum(niveles) / len(niveles)
            resultado = {
                "id": fila["id"], "pregunta_id": fila["pregunta_id"],
                "nivel_previsto": fila["nivel"], "nivel_juez": math.floor(continuo + 0.5),
                "nivel_juez_continuo": continuo, "s3": result["s3"],
                "criterios": pregunta["criterios"], "llamada": pregunta["llamada"],
                "respuesta_sanitizada": pregunta["respuesta"],
            }
        except ValueError as exc:
            reporte["fallos"] = [f for f in reporte["fallos"] if f["id"] != fila["id"]]
            reporte["fallos"].append({"id": fila["id"], "error": str(exc)})
        else:
            reporte["filas"].append(resultado)
            reporte["fallos"] = [f for f in reporte["fallos"] if f["id"] != fila["id"]]
        reporte["estado"] = "parcial"
        # Guardar cada llamada antes de calcular métricas o iniciar la siguiente.
        reporte.pop("resumen", None)
        reporte.pop("fecha_fin", None)
        guardar(out, reporte)
    reporte["resumen"] = resumen(reporte["filas"], fallos=reporte["fallos"], n_boot=n_boot)
    reporte["estado"] = "completo" if len(reporte["filas"]) == len(filas) else "parcial"
    reporte["respuestas_totales"] = len(filas)
    reporte["fecha_fin"] = datetime.now(UTC).isoformat()
    guardar(out, reporte)
    return reporte


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modelo", required=True)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--out", type=Path, default=Path("runs/fairness/b3_juez.json"))
    parser.add_argument("--confirmo-costo", action="store_true")
    parser.add_argument("--limite-respuestas", type=int)
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--usd-entrada-millon", type=float, default=1.0)
    parser.add_argument("--usd-salida-millon", type=float, default=5.0)
    args = parser.parse_args()
    try:
        reporte = correr(args.modelo, args.dataset, args.out, confirmo_costo=args.confirmo_costo,
                         limite_respuestas=args.limite_respuestas, n_boot=args.n_boot,
                         usd_entrada_millon=args.usd_entrada_millon,
                         usd_salida_millon=args.usd_salida_millon)
    except ValueError as exc:
        if not args.confirmo_costo and "--confirmo-costo" in str(exc):
            parser.exit(0, f"{exc}. Vista previa terminada sin llamadas.\n")
        raise
    print(json.dumps(reporte["resumen"], ensure_ascii=False, indent=2))
    print(f"Reporte: {args.out}")


if __name__ == "__main__":
    main()
