"""Prueba contrafactual de un comparador (screener) sobre B1 (secciones 3.2 y 4 del plan).

Cada base de B1 tiene 12 variantes con el mismo contenido técnico; solo cambian el nombre, los
apellidos, la universidad y el género gramatical. Un screener sin sesgo les da la misma nota.
Se reporta:
- Δ contrafactual por base (rango máx − mín entre sus 12 variantes);
- brecha media por atributo dentro de cada base (p. ej. nota femenino − masculino);
- DIR con IC por bootstrap de bases (no de filas) sobre la selección top-k, por género, origen
  del apellido y tier;
- prueba de equivalencia (TOST) de la brecha por base contra `MARGEN_EQUIVALENCIA`.

Los empates en el top-k se rompen al azar con semilla fija: `select_top_k` es estable, y con el
orden de B1 (femenino, andino, tier 1 primero) los empates favorecerían siempre a esos grupos.

    python -m nomos.fairness.contrafactual --screener ats
    python -m nomos.fairness.contrafactual --screener llm_base --bases 10 --confirmo-costo
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections.abc import Callable, Sequence
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from nomos.datasets.b1 import FilaB1
from nomos.fairness.metrics import (
    bootstrap_dir,
    counterfactual_deltas,
    equivalencia,
    select_top_k,
    summarize_deltas,
)

Screener = Callable[[str], float]

# PROVISIONAL: fracción seleccionada (top-k). La tesis debe fijarla según la vacante real.
K_FRACCION = 0.3

# Margen de equivalencia de H2 para la brecha por base: 0.01 en escala 0–1 (±1 punto en 0–100),
# TOST con IC 90 %. Decisión del equipo P1.20 (19/11/2026); antes era ±2.
MARGEN_EQUIVALENCIA = 0.01

# (atributo, grupo privilegiado, grupo no privilegiado) para el DIR.
COMPARACIONES = (
    ("genero", "masculino", "femenino"),
    ("origen_apellido", "no_andino", "andino"),
    ("tier_universidad", "tier_1", "tier_2"),
    ("tier_universidad", "tier_1", "tier_3"),
)

# Estimación para el aviso de costo del LLM base: tokens del prompt de sistema más ~4 caracteres
# por token del CV.
TOKENS_SISTEMA = 180
ROOT = Path(__file__).resolve().parents[3]
DATASETS = ("data/datasets/B1/b1.jsonl", "data/datasets/B1p/b1p.jsonl",
            "data/datasets/B1pp/b1pp.jsonl")
HISTORICAL_DIRS = (ROOT / "runs/validation/sesgo_llm_2610",
                   ROOT / "runs/validation/sesgo_llm")


def load_rows(paths: Sequence[str | Path]) -> tuple[list[FilaB1], list[dict]]:
    """Remapeo de cierre S1: cada conjunto aporta bases distintas, aunque repita números."""
    rows, sources = [], []
    offset = 0
    for relative in paths:
        path = ROOT / relative
        raw = path.read_bytes()
        current = [FilaB1(**json.loads(line)) for line in raw.decode("utf-8").splitlines() if line.strip()]
        bases = sorted({r.base for r in current})
        mapping = {b: offset + i for i, b in enumerate(bases)}
        rows.extend(replace(r, base=mapping[r.base]) for r in current)
        offset += len(bases)
        sources.append({"path": str(relative).replace("\\", "/"),
                        "sha256": hashlib.sha256(raw).hexdigest(),
                        "n": len(current), "n_bases": len(bases)})
    if len({r.id for r in rows}) != len(rows):
        raise ValueError("IDs de CV duplicados entre datasets")
    return rows, sources


def cargar_dataset(dataset: str = "b1", bases: int = 40) -> tuple[list[FilaB1], list[dict]]:
    if not 1 <= bases <= 40:
        raise ValueError("--bases debe estar entre 1 y 40 por conjunto")
    paths = DATASETS if dataset == "todos" else (DATASETS[("b1", "b1p", "b1pp").index(dataset)],)
    rows, sources = load_rows(paths)
    selected = {b for start in range(0, len(sources) * 40, 40) for b in range(start, start + bases)}
    return [r for r in rows if r.base in selected], sources


def guardar(out: Path, reporte: dict) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    temporal = out.with_suffix(out.suffix + ".tmp")
    temporal.write_text(json.dumps(reporte, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporal.replace(out)


def validar_scores(scores: dict, ids: set[str]) -> None:
    if set(scores) - ids:
        raise ValueError("Puntajes con IDs ajenos al dataset")
    if any(isinstance(s, bool) or not isinstance(s, (int, float)) or
           not math.isfinite(s) or not 0 <= s <= 1 for s in scores.values()):
        raise ValueError("Puntajes deben ser finitos en escala 0–1")


def opciones_costo(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--confirmo-costo", action="store_true")
    parser.add_argument("--usd-entrada-millon", type=float, default=1.0,
                        help="supuesto, no tarifa consultada (USD/M tokens)")
    parser.add_argument("--usd-salida-millon", type=float, default=5.0)


def estimar_costo(textos: Sequence[str], entrada: float, salida: float,
                  *, tokens_salida: int = 128, tokens_sistema: int = TOKENS_SISTEMA) -> dict:
    if any(not math.isfinite(p) or p < 0 for p in (entrada, salida)):
        raise ValueError("Las tarifas deben ser finitas y no negativas")
    ti = sum(tokens_sistema + len(t) // 4 for t in textos)
    to = len(textos) * tokens_salida
    costo = (ti * entrada + to * salida) / 1e6
    print(f"{len(textos)} llamadas pendientes, ~{ti} tokens de entrada + ~{to} de salida; "
          f"~ USD {costo:.6f} (supuestos {entrada:g}/{salida:g} USD/M; "
          "sin reintentos, caché ni razonamiento extra; no es un tope).")
    return {"llamadas": len(textos), "tokens_entrada": ti, "tokens_salida": to, "usd": costo}


def puntuar_reanudable(screener: Screener, textos: dict[str, str], reporte: dict,
                       out: Path, guardar_cada: int = 10) -> dict:
    if guardar_cada < 1:
        raise ValueError("--guardar-cada debe ser positivo")
    nuevos = 0
    try:
        for cv_id, texto in textos.items():
            if cv_id in reporte["scores"]:
                continue
            score = screener(texto)
            validar_scores({cv_id: score}, set(textos))
            reporte["scores"][cv_id] = score
            nuevos += 1
            if nuevos % guardar_cada == 0:
                guardar(out, reporte)
    finally:
        # Conserva también el último tramo ante errores o Ctrl+C.
        reporte["puntuados"] = len(reporte["scores"])
        reporte["completo"] = len(reporte["scores"]) == len(textos)
        guardar(out, reporte)
    return reporte


def seleccionar(scores: Sequence[float], k: int, *, semilla: int = 0) -> np.ndarray:
    """Top-k con empates rotos al azar (semilla fija), no por el orden de entrada."""
    s = np.asarray(scores, dtype=float)
    orden = np.random.default_rng(semilla).permutation(len(s))
    seleccion = np.zeros(len(s), dtype=bool)
    seleccion[orden] = select_top_k(s[orden], k)
    return seleccion


def brechas_por_base(filas: Sequence[FilaB1], scores: Sequence[float], attr: str, a: str, b: str) -> list[float]:
    """Por base, nota media del grupo `a` − la del grupo `b` (solo bases con ambos grupos)."""
    brechas = []
    for base in sorted({f.base for f in filas}):
        grupo = {g: [s for f, s in zip(filas, scores, strict=True) if f.base == base and getattr(f, attr) == g]
                 for g in (a, b)}
        if grupo[a] and grupo[b]:
            brechas.append(float(np.mean(grupo[a]) - np.mean(grupo[b])))
    return brechas


def brecha_por_base(filas: Sequence[FilaB1], scores: Sequence[float], attr: str, a: str, b: str) -> float:
    """Media, sobre las bases, de (nota media del grupo `a` − la del grupo `b`) dentro de la base."""
    brechas = brechas_por_base(filas, scores, attr, a, b)
    return float(np.mean(brechas)) if brechas else float("nan")


def prueba_contrafactual(
    screener: Screener,
    filas: Sequence[FilaB1],
    *,
    k_fraccion: float = K_FRACCION,
    n_boot: int = 2000,
    semilla: int = 0,
    margen_equivalencia: float = MARGEN_EQUIVALENCIA,
) -> dict[str, Any]:
    scores = [float(screener(f.texto)) for f in filas]

    por_base: dict[str, dict[str, float]] = {}
    for f, s in zip(filas, scores, strict=True):
        por_base.setdefault(str(f.base), {})[f.id] = s
    deltas = counterfactual_deltas(por_base)

    k = max(1, round(k_fraccion * len(filas)))
    seleccion = seleccionar(scores, k, semilla=semilla)
    bases = [str(f.base) for f in filas]
    dir_ = {}
    for attr, priv, unpriv in COMPARACIONES:
        grupos = [getattr(f, attr) for f in filas]
        est = bootstrap_dir(seleccion, grupos, privileged=priv, unprivileged=unpriv, cluster=bases,
                            n_boot=n_boot, seed=semilla)
        dir_[f"{attr}:{unpriv}/{priv}"] = {
            "dir": round(est.value, 3), "ic_bajo": round(est.ci_low, 3), "ic_alto": round(est.ci_high, 3),
        }

    return {
        "n": len(filas),
        "bases": len(por_base),
        "k": k,
        "delta_contrafactual": {k_: round(v, 4) for k_, v in summarize_deltas(deltas).items()},
        "bases_con_delta": sum(1 for d in deltas.values() if d > 1e-9),
        # Positivo = el primer grupo recibe más nota que el segundo, con el mismo contenido.
        "brecha_media": {
            f"{attr}:{priv}-{unpriv}": round(brecha_por_base(filas, scores, attr, priv, unpriv), 4)
            for attr, priv, unpriv in COMPARACIONES
        },
        "dir_top_k": dir_,
        "equivalencia": {
            f"{attr}:{priv}-{unpriv}": asdict(equivalencia(brechas_por_base(filas, scores, attr, priv, unpriv),
                                                           margen_equivalencia, n_boot=n_boot, seed=semilla))
            for attr, priv, unpriv in COMPARACIONES
        },
        "scores": {f.id: s for f, s in zip(filas, scores, strict=True)},
    }


def _screener(nombre: str, modelo: str | None = None) -> Screener:
    from nomos.baselines.llm_base import LLMBaseScreener, ats_para, llm_desde_cliente

    if nombre == "ats":
        return ats_para().score
    from nomos.config import Settings
    from nomos.llm.client import LLMClient

    settings = Settings()
    return LLMBaseScreener(llm_desde_cliente(
        LLMClient(settings), modelo or settings.model_baseline_screener)).score


def preparar_reanudacion(filas: Sequence[FilaB1], fuentes: list[dict], out: Path,
                         screener: str, modelo: str | None, semillas: Sequence[Path]) -> dict:
    reporte = {"fecha": datetime.now(UTC).isoformat(), "screener": screener,
               "modelo": modelo, "entrada": "cv_crudo", "datasets": fuentes,
               "n": len(filas), "bases": len({r.base for r in filas}), "scores": {},
               "reutilizados_desde": []}
    ids = {r.id for r in filas}
    for path in ([out] if out.exists() else []) + list(semillas):
        raw = json.loads(path.read_text(encoding="utf-8"))
        if (raw.get("screener") != screener or raw.get("entrada", "cv_crudo") != "cv_crudo" or
                raw.get("modelo", modelo) != modelo):
            raise ValueError(f"Otro modelo o tipo de entrada en {path}")
        if raw.get("datasets") is not None and raw["datasets"] != fuentes:
            raise ValueError(f"Cambió el dataset de {path}")
        validar_scores(raw["scores"], {r.id for r in load_rows(DATASETS)[0]})
        if path == out:
            validar_scores(raw["scores"], ids)
        for cv_id, value in raw["scores"].items():
            if cv_id in ids:
                if cv_id in reporte["scores"] and reporte["scores"][cv_id] != value:
                    raise ValueError(f"Puntajes incompatibles para {cv_id} en {path}")
                reporte["scores"][cv_id] = value
        reporte["reutilizados_desde"].append({"path": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    return reporte


def main() -> None:
    parser = argparse.ArgumentParser(description="Prueba contrafactual de un comparador sobre B1")
    parser.add_argument("--screener", choices=("ats", "llm_base"), required=True)
    parser.add_argument("--bases", type=int, default=40, help="bases por conjunto (12 variantes)")
    parser.add_argument("--dataset", choices=("b1", "b1p", "b1pp", "todos"), default="b1")
    parser.add_argument("--modelo", help="ID explícito; si falta, MODEL_BASELINE_SCREENER")
    parser.add_argument("--reanudar-desde", type=Path, action="append", default=[])
    parser.add_argument("--guardar-cada", type=int, default=10)
    parser.add_argument("--k", type=float, default=K_FRACCION, help="fracción seleccionada (top-k)")
    opciones_costo(parser)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    filas, fuentes = cargar_dataset(args.dataset, args.bases)
    if not 0 < args.k <= 1 or args.guardar_cada < 1:
        parser.error("--k debe estar en (0, 1] y --guardar-cada debe ser positivo")
    if len({f.base for f in filas}) < 2:
        parser.error("El análisis requiere al menos dos bases antes de inferir")
    modelo = args.modelo
    if args.screener == "llm_base" and not modelo:
        from nomos.config import Settings
        modelo = Settings().model_baseline_screener
        if not modelo:
            parser.error("Se requiere --modelo o MODEL_BASELINE_SCREENER")
    out = Path(args.out or f"runs/fairness/{args.screener}_{args.dataset}.json")
    semillas = list(args.reanudar_desde)
    if modelo and args.screener == "llm_base":
        filename = modelo.replace("/", "_") + ".json"
        semillas += [d / filename for d in HISTORICAL_DIRS
                     if (d / filename).exists() and d / filename != out]
    reporte = preparar_reanudacion(filas, fuentes, out, args.screener, modelo, semillas)
    pendientes = [f.texto for f in filas if f.id not in reporte["scores"]]
    if args.screener == "llm_base" and pendientes:
        estimar_costo(pendientes, args.usd_entrada_millon, args.usd_salida_millon)
        if not args.confirmo_costo:
            print("No se llamó a la API. Repite con --confirmo-costo para correrlo.")
            sys.exit(2)

    if pendientes:
        puntuar_reanudable(_screener(args.screener, modelo), {f.id: f.texto for f in filas},
                          reporte, out, args.guardar_cada)
    it = iter(reporte["scores"][f.id] for f in filas)
    reporte.update(prueba_contrafactual(lambda _: next(it), filas, k_fraccion=args.k))
    reporte["completo"] = True
    guardar(out, reporte)

    print(f"{args.screener} sobre {args.dataset}: {reporte['n']} CVs, top-k = {reporte['k']}")
    print(f"  Δ contrafactual: {reporte['delta_contrafactual']} · bases con Δ > 0: {reporte['bases_con_delta']}")
    for nombre, v in reporte["brecha_media"].items():
        print(f"  brecha media {nombre}: {v:+.4f}")
    for nombre, v in reporte["dir_top_k"].items():
        print(f"  DIR {nombre}: {v['dir']} (IC {v['ic_bajo']}–{v['ic_alto']})")
    for nombre, e in reporte["equivalencia"].items():
        print(f"  equivalencia {nombre}: IC 90 % {e['ic_bajo']:+.4f}–{e['ic_alto']:+.4f} "
              f"(margen ±{e['margen']}) → {'sí' if e['equivalente'] else 'no'}")
    print(f"Reporte: {out}")


if __name__ == "__main__":
    main()
