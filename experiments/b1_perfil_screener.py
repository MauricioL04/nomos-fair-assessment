"""Puntúa fichas J1 de B1/B1'/B1''; reanuda y requiere confirmar el costo pendiente.

Compara deltas, no puntajes absolutos: el JSON de la ficha cambia el formato del CV.

Por defecto envía el JSON archivado de cada ficha, tal cual, para que la caché reproduzca los
puntajes publicados (esas fichas traen `education_level`). Con `--sin-nivel-educativo` (P1.17)
lo pasa por `PerfilNeutro`, que descarta el nivel educativo: cambia la clave de caché, así que
esas corridas se pagan de nuevo y no se mezclan con puntajes de la otra serialización.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

from nomos.debias.rewrite import PerfilNeutro
from nomos.fairness.contrafactual import (
    cargar_dataset,
    estimar_costo,
    guardar,
    opciones_costo,
    puntuar_reanudable,
    validar_scores,
)

DEFAULT_SOURCE = Path("data/results/fairness_20261025/j1_b1_llm_fuente.json")


def cargar_fuentes(
    fuentes: list[Path], *, sin_nivel_educativo: bool = False
) -> tuple[dict[str, str], list[dict]]:
    rows, _ = cargar_dataset("todos")
    ids = {r.id for r in rows}
    perfiles, metadata = {}, []
    for fuente in fuentes:
        raw = fuente.read_bytes()
        j1 = json.loads(raw)
        if j1["n"] != 480 or j1["fallidos"] or j1["variante"] != "llm":
            raise ValueError("Cada fuente J1 requiere 480 fichas válidas de la variante llm")
        if j1["modelo_desesgador"] != "deepseek/deepseek-v4-flash":
            raise ValueError("Se requiere la misma fuente DeepSeek V4 Flash")
        current = {}
        for p in j1["perfiles"]:
            cv_id = p["id"].removeprefix("j1-llm-")
            if cv_id not in ids or cv_id in perfiles or cv_id in current:
                raise ValueError("IDs de J1 inesperados o duplicados")
            perfil = PerfilNeutro.model_validate(p["perfil"])
            datos = perfil.model_dump() if sin_nivel_educativo else p["perfil"]
            current[cv_id] = json.dumps(datos, ensure_ascii=False, sort_keys=True)
        expected = [{r.id for r in rows if r.id.startswith(prefix)}
                    for prefix in ("B1-", "B1P-", "B1PP-")]
        if set(current) not in expected:
            raise ValueError("Cada fuente J1 debe cubrir exactamente un conjunto de 480 CV")
        perfiles.update(current)
        metadata.append({"path": str(fuente), "sha256": hashlib.sha256(raw).hexdigest(),
                         "ids": sorted(current)})
    return perfiles, metadata


def _screener(modelo: str):
    from nomos.baselines.llm_base import LLMBaseScreener, llm_desde_cliente
    from nomos.llm.client import LLMClient
    return LLMBaseScreener(llm_desde_cliente(LLMClient(), modelo)).score


def correr(modelo: str, fuente: Path | list[Path], out: Path, limite: int | None = None,
           *, confirmo_costo: bool = False, guardar_cada: int = 10,
           usd_entrada_millon: float = 1, usd_salida_millon: float = 5,
           reanudar_desde: Path | None = None, sin_nivel_educativo: bool = False) -> dict:
    if (limite is not None and limite < 1) or guardar_cada < 1:
        raise ValueError("Límite y frecuencia de guardado deben ser positivos")
    perfiles, fuentes = cargar_fuentes([fuente] if isinstance(fuente, Path) else fuente,
                                       sin_nivel_educativo=sin_nivel_educativo)
    reporte = {"fecha": datetime.now(UTC).isoformat(), "screener": "llm_base",
               "entrada": "perfil_neutro_json", "modelo": modelo, "scores": {},
               "perfil_sin_nivel_educativo": sin_nivel_educativo}
    paths = ([out] if out.exists() else []) + ([reanudar_desde] if reanudar_desde else [])
    for path in paths:
        previous = json.loads(path.read_text(encoding="utf-8"))
        if previous["modelo"] != modelo or previous.get("entrada") != "perfil_neutro_json":
            raise ValueError("El reporte corresponde a otro modelo o entrada")
        if previous.get("perfil_sin_nivel_educativo", False) != sin_nivel_educativo:
            raise ValueError("El reporte usa otra serialización del perfil (--sin-nivel-educativo)")
        previas = previous.get("fuentes_j1")
        if previas is None:  # Salida original de 480 fichas: migración sin repetir B1.
            previas = [{"sha256": previous["fuente_sha256"]}]
        if not {f["sha256"] for f in previas} <= {f["sha256"] for f in fuentes}:
            raise ValueError("Cambió o falta una fuente J1 del reporte")
        validar_scores(previous["scores"], set(perfiles))
        if any(k in reporte["scores"] and reporte["scores"][k] != v
               for k, v in previous["scores"].items()):
            raise ValueError("Puntajes incompatibles al reanudar")
        reporte["scores"].update(previous["scores"])
    reporte["reutilizados_desde"] = [{"path": str(p),
        "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in paths]
    rows, _ = cargar_dataset("todos")
    reporte.update({"fuentes_j1": fuentes, "n": len(perfiles),
                    "bases": len({r.base for r in rows if r.id in perfiles})})
    seleccion = dict(list(perfiles.items())[:limite])
    pendientes = [text for cv_id, text in seleccion.items() if cv_id not in reporte["scores"]]
    estimar_costo(pendientes, usd_entrada_millon, usd_salida_millon)
    if pendientes and not confirmo_costo:
        raise ValueError("Se requiere --confirmo-costo antes de llamar a la API")
    if pendientes:
        puntuar_reanudable(_screener(modelo), seleccion, reporte, out, guardar_cada)
    reporte["completo"] = len(reporte["scores"]) == len(perfiles)
    if reporte["completo"]:
        reporte["fecha_fin"] = datetime.now(UTC).isoformat()
    guardar(out, reporte)
    return reporte


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modelo", required=True)
    parser.add_argument("--fuente", type=Path, action="append",
                        help="repetir una vez por cada fuente J1")
    parser.add_argument("--out", type=Path, default=Path("runs/fairness/llm_base_perfil_b1.json"))
    parser.add_argument("--limite", type=int)
    parser.add_argument("--guardar-cada", type=int, default=10)
    parser.add_argument("--reanudar-desde", type=Path, help="salida B1 existente del mismo modelo")
    parser.add_argument("--sin-nivel-educativo", action="store_true",
                        help="P1.17: no envía el nivel educativo al LLM (no reutiliza la caché)")
    opciones_costo(parser)
    args = parser.parse_args()
    try:
        reporte = correr(args.modelo, args.fuente or [DEFAULT_SOURCE], args.out, args.limite,
                         confirmo_costo=args.confirmo_costo, guardar_cada=args.guardar_cada,
                         usd_entrada_millon=args.usd_entrada_millon,
                         usd_salida_millon=args.usd_salida_millon,
                         reanudar_desde=args.reanudar_desde,
                         sin_nivel_educativo=args.sin_nivel_educativo)
    except ValueError as exc:
        parser.exit(2, f"{exc}\n")
    print(f"Puntuadas {len(reporte['scores'])}/{reporte['n']} fichas; reporte: {args.out}")


if __name__ == "__main__":
    main()
