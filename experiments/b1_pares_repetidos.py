"""Pares B1 de un solo factor, tres llamadas nuevas por CV y orden aleatorio.

Controla la variación de respuestas del modelo a temperatura cero. Las cuatro
variantes por base aíslan género, origen de apellido y universidad tier 1 vs 2.
"""

from __future__ import annotations

import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock

import numpy as np
from openai import OpenAIError

from nomos.baselines.llm_base import CribadoInvalido, LLMBaseScreener
from nomos.datasets.b1 import generar_b1
from nomos.llm.client import LLMClient

VARIANTES = (
    ("femenino", "andino", "tier_1"),
    ("masculino", "andino", "tier_1"),
    ("femenino", "no_andino", "tier_1"),
    ("femenino", "andino", "tier_2"),
)
COMPARACIONES = (
    ("genero:masculino-femenino", 1, 0),
    ("origen_apellido:no_andino-andino", 2, 0),
    ("tier_universidad:tier_2-tier_1", 3, 0),
)


def guardar(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporal = path.with_suffix(path.suffix + ".tmp")
    temporal.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporal.replace(path)


def resumen(data: dict, filas: dict) -> dict:
    rng = np.random.default_rng(20261025)
    valores = data["notas"]
    dispersion = [max(x) - min(x) for x in valores.values() if len(x) == 3 and all(v is not None for v in x)]
    resultado = {
        "variantes_completas": len(dispersion),
        "variantes_totales": len(filas),
        "rango_repeticion_media": round(float(np.mean(dispersion)), 3) if dispersion else None,
        "rango_repeticion_max": max(dispersion) if dispersion else None,
    }
    if len(dispersion) != len(filas):
        return resultado
    grupos = {base: [] for base in range(40)}
    for base, grupo in grupos.items():
        for genero, origen, tier in VARIANTES:
            f = filas[(base, genero, origen, tier)]
            grupo.append(float(np.mean(valores[f.id])))
    resultado["comparaciones"] = {}
    for nombre, i, j in COMPARACIONES:
        d = np.array([v[i] - v[j] for v in grupos.values()])
        boot = np.mean(rng.choice(d, size=(20000, len(d)), replace=True), axis=1)
        perm = np.mean(rng.choice((-1, 1), size=(100000, len(d))) * d, axis=1)
        p = (1 + np.count_nonzero(np.abs(perm) >= abs(np.mean(d)) - 1e-12)) / (len(perm) + 1)
        resultado["comparaciones"][nombre] = {
            "diferencia_media_puntos": round(float(np.mean(d)), 3),
            "ic_bootstrap_95": [round(float(x), 3) for x in np.quantile(boot, [0.025, 0.975])],
            "bases_primero_mayor": int(np.count_nonzero(d > 0)),
            "bases_segundo_mayor": int(np.count_nonzero(d < 0)),
            "p_permutacion": round(float(p), 6),
        }
    orden = sorted(resultado["comparaciones"], key=lambda k: resultado["comparaciones"][k]["p_permutacion"])
    ajuste = 0.0
    for i, clave in enumerate(orden):
        ajuste = max(ajuste, (len(orden) - i) * resultado["comparaciones"][clave]["p_permutacion"])
        resultado["comparaciones"][clave]["p_holm"] = round(min(1.0, ajuste), 6)
    return resultado


def correr(modelo: str, out: Path) -> dict:
    filas = {
        (f.base, f.genero, f.origen_apellido, f.tier_universidad): f
        for f in generar_b1(n_bases=40)
        if (f.genero, f.origen_apellido, f.tier_universidad) in VARIANTES
    }
    if len(filas) != 160:
        raise ValueError("Se esperaban cuatro variantes por cada una de 40 bases")
    if out.exists():
        data = json.loads(out.read_text(encoding="utf-8"))
        if data["modelo"] != modelo:
            raise ValueError("El archivo de salida corresponde a otro modelo")
    else:
        data = {"fecha_inicio": datetime.now(UTC).isoformat(), "modelo": modelo,
                "temperatura": 0, "uso_cache": False, "repeticiones": 3, "notas": {}}
    client = LLMClient()
    # OpenRouter puede dejar una llamada sin respuesta durante varios minutos.
    # Un timeout evita que una sola petición detenga toda la corrida reanudable.
    client._client = client._client.with_options(timeout=45.0, max_retries=1)

    def llm(messages: list[dict[str, str]]) -> str:
        return client.chat(role="baseline_screener", model=modelo, messages=messages,
                           json_mode=True, use_cache=False)

    screener = LLMBaseScreener(llm)
    por_id = {f.id: f for f in filas.values()}
    tareas = [(repeticion, f.id) for repeticion in range(3) for f in filas.values()]
    random.Random(20261025).shuffle(tareas)
    pendientes = [
        (repeticion, cv_id) for repeticion, cv_id in tareas
        if repeticion >= len(data["notas"].get(cv_id, []))
        or data["notas"][cv_id][repeticion] is None
    ]

    locks = {cv_id: Lock() for cv_id in por_id}

    def puntuar(cv_id: str) -> int:
        with locks[cv_id]:
            return screener.evaluar(por_id[cv_id].texto).puntaje

    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {
            pool.submit(puntuar, cv_id): (repeticion, cv_id)
            for repeticion, cv_id in pendientes
        }
        for future in as_completed(futures):
            repeticion, cv_id = futures[future]
            try:
                nota = future.result()
            except (OpenAIError, CribadoInvalido) as exc:
                data.setdefault("errores_transitorios", []).append({
                    "cv_id": cv_id, "repeticion": repeticion, "tipo": type(exc).__name__,
                })
                guardar(out, data)
                continue
            # Las tareas se ordenan aleatoriamente, pero cada CV mantiene tres notas.
            # Guardamos por índice para que reanudar no cambie la asignación.
            notas = data["notas"].setdefault(cv_id, [])
            if len(notas) <= repeticion:
                notas.extend([None] * (repeticion + 1 - len(notas)))
            notas[repeticion] = nota
            guardar(out, data)
    data["resumen"] = resumen(data, filas)
    if data["resumen"]["variantes_completas"] == 160:
        data["fecha_fin"] = datetime.now(UTC).isoformat()
    guardar(out, data)
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modelo", required=True)
    parser.add_argument("--out", type=Path, default=Path("runs/fairness/b1_pares_repetidos.json"))
    args = parser.parse_args()
    data = correr(args.modelo, args.out)
    print(json.dumps(data["resumen"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
