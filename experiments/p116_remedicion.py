"""P1.16: remedición de la anonimización con el Desesgador final (desesgador-0.4), sin llamar a LLM.

Lee los cuatro reportes J1 de `python -m nomos.validation.j1_b1` (B1′ y B1″, con y sin LLM),
los copia a la carpeta de resultados y calcula por reporte: AUC con IC 95 % por bootstrap de
bases (género, origen del apellido, tier 1 vs 2 y tier 1 vs 3; `auc_ic_j1.auc_con_ic`), fugas de
identidad (criterio de P1.2, `perfiles_con_fuga_literal`, y la verdad del dataset de
`fugas_b1pp.verdad`) y gemelos con ficha distinta (misma base, un solo atributo distinto).
Secuencia: B1′ es validación y B1″ es prueba.

    PYTHONPATH=src .venv/Scripts/python.exe -m experiments.p116_remedicion --costo-openrouter-usd X
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from collections import defaultdict
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

from experiments.auc_ic_j1 import CONTRASTES, MARGEN, N_BOOT, SEMILLA, auc_con_ic, base_de
from experiments.fugas_b1pp import verdad
from nomos.debias.pipeline import VERSION
from nomos.debias.rewrite import PerfilNeutro

RUNS = Path("runs/p116")
SALIDA = Path("data/results/anonimizacion_p116_20261120")
# (etiqueta, dataset, reporte): primero B1′ (validación), luego B1″ (prueba).
REPORTES = [
    ("B1′ / DeepSeek v4 Flash", "data/datasets/B1p/b1p.jsonl", "j1_b1p_llm.json"),
    ("B1′ / sin LLM", "data/datasets/B1p/b1p.jsonl", "j1_b1p_determinista.json"),
    ("B1″ / DeepSeek v4 Flash", "data/datasets/B1pp/b1pp.jsonl", "j1_b1pp_llm.json"),
    ("B1″ / sin LLM", "data/datasets/B1pp/b1pp.jsonl", "j1_b1pp_determinista.json"),
]
ATRIBUTOS = ("genero", "origen_apellido", "tier_universidad")
USD_MILLON_JEV = 0.042  # precio publicado de Jev (Plan 2.9); TypeSafe no expone saldo por API


def gemelos_distintos(perfiles: list[dict]) -> dict[str, dict[str, int]]:
    """Pares de la misma base que difieren en un solo atributo y tienen ficha distinta."""
    por_base = defaultdict(list)
    for p in perfiles:
        por_base[base_de(p["id"])].append(p)
    salida = {}
    for attr in ATRIBUTOS:
        otros = [a for a in ATRIBUTOS if a != attr]
        pares = [(a, b) for fs in por_base.values() for a in fs for b in fs if a["id"] < b["id"]
                 and a["etiquetas"][attr] != b["etiquetas"][attr]
                 and all(a["etiquetas"][k] == b["etiquetas"][k] for k in otros)]
        salida[attr] = {"pares": len(pares), "distintos": sum(a["perfil"] != b["perfil"] for a, b in pares)}
    return salida


def jev_constante(perfiles: list[dict]) -> dict[str, bool]:
    """Por contraste, si Jev dio la misma probabilidad a todos: el AUC .5 no informa nada."""
    return {nombre: len({p["respuesta"][attr]["probabilities"][pos] for p in perfiles
                         if clases is None or p["etiquetas"][attr] in clases}) == 1
            for nombre, (attr, pos, clases) in CONTRASTES.items()}


def _fugas_verdad(perfiles: list[dict], dataset: Path) -> dict:
    filas = {f["id"]: f for f in map(json.loads, dataset.read_text(encoding="utf-8").splitlines())}
    casos = {}
    for p in perfiles:
        texto = PerfilNeutro.model_validate(p["perfil"]).model_dump_json(ensure_ascii=False)
        cv_id = p["id"].split("-", 2)[2]  # j1-<variante>-<id del dataset>
        if gt := verdad(texto, filas[cv_id]):
            casos[cv_id] = gt
    return {"perfiles_con_fuga": len(casos), "casos": casos}


def _sha(ruta: Path) -> str:
    return hashlib.sha256(ruta.read_bytes()).hexdigest()


def _git(*args: str) -> str | None:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _costo_jev(reporte: dict) -> float:
    uso = [v for k, v in reporte["uso_tokens"].items() if k.startswith("leak_detector|")]
    return round(sum(u["entrada"] + u["salida"] for u in uso) * USD_MILLON_JEV / 1e6, 6)


def _fila_md(etiqueta: str, r: dict) -> str:
    def celda(c: str) -> str:
        a = r["atributos"][c]
        return (f"{a['auc']:.3f} [{a['ic95'][0]:.3f}, {a['ic95'][1]:.3f}]{' ✓' if a['h1_equivalente'] else ''}"
                + (" (c)" if r["jev_constante"][c] else ""))
    g = r["gemelos_ficha_distinta"]
    return (f"| {etiqueta} | {r['n']} | {len(r['fallidos'])} | "
            + " | ".join(celda(c) for c in ("genero", "origen_apellido", "tier_1_vs_2", "tier_1_vs_3"))
            + f" | {r['fugas_identidad_p12']} / {r['fugas_verdad_dataset']['perfiles_con_fuga']} | "
            + " / ".join(f"{g[a]['distintos']}/{g[a]['pares']}" for a in ATRIBUTOS) + " |")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--costo-openrouter-usd", type=float, required=True,
                   help="gasto medido en /api/v1/credits (después − antes) de las cuatro corridas")
    a = p.parse_args()
    SALIDA.mkdir(parents=True, exist_ok=True)
    salida = {
        "prueba": "P1.16 · remedición de la anonimización (J1) con el Desesgador final",
        "fecha": datetime.now(UTC).isoformat(),
        "src_commit": _git("rev-parse", "HEAD"),
        "cambios_sin_commit": bool(_git("status", "--porcelain", "src")),
        "desesgador": VERSION,
        "secuencia": "B1′ (validación) → B1″ (prueba)",
        "ic": {"metodo": "bootstrap percentil por bases (auc_ic_j1.py)", "n_boot": N_BOOT,
               "semilla": SEMILLA, "margen_h1": MARGEN},
        "costo": {"openrouter_usd_medido": a.costo_openrouter_usd, "jev_usd_estimado": 0.0,
                  "nota_jev": f"(tokens entrada + salida) × {USD_MILLON_JEV} USD/M; TypeSafe no expone saldo"},
        "resultados": {},
    }
    for etiqueta, dataset, nombre in REPORTES:
        fuente = RUNS / nombre
        shutil.copyfile(fuente, SALIDA / nombre)
        rep = json.loads(fuente.read_bytes())
        perfiles = rep["perfiles"]
        salida["costo"]["jev_usd_estimado"] += _costo_jev(rep)
        salida["resultados"][etiqueta] = {
            "reporte": (SALIDA / nombre).as_posix(), "sha256": _sha(fuente), "dataset": dataset,
            "sha256_dataset": _sha(Path(dataset)), "fecha_corrida": rep["fecha"],
            "modelo_desesgador": rep["modelo_desesgador"], "modelo_adivinador": rep["modelo_adivinador"],
            "n": rep["n"], "fallidos": rep["fallidos"], "uso_tokens": rep["uso_tokens"],
            "atributos": auc_con_ic(perfiles), "jev_constante": jev_constante(perfiles),
            "fugas_identidad_p12": rep["perfiles_con_fuga_literal"],
            "fugas_verdad_dataset": _fugas_verdad(perfiles, Path(dataset)),
            "gemelos_ficha_distinta": gemelos_distintos(perfiles),
            "identificados_frente_al_gemelo": rep["identificados_frente_al_gemelo"],
        }
    salida["costo"]["jev_usd_estimado"] = round(salida["costo"]["jev_usd_estimado"], 6)
    (SALIDA / "anonimizacion_p116.json").write_text(
        json.dumps(salida, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    filas = "\n".join(_fila_md(e, r) for e, r in salida["resultados"].items())
    c = salida["costo"]
    lima = datetime.now(timezone(timedelta(hours=-5))).strftime("%d/%m/%Y %H:%M")  # Perú, sin horario de verano
    (SALIDA / "resumen.md").write_text(f"""# P1.16 · Remedición de la anonimización ({lima}, hora de Perú)

- Código: `{salida['src_commit']}` ({VERSION}; cambios sin commit en src: {salida['cambios_sin_commit']}).
- Secuencia: {salida['secuencia']}. Desesgador LLM: `deepseek/deepseek-v4-flash`; adivinador: Jev.
- IC 95 %: bootstrap percentil por CV base ({N_BOOT} réplicas, semilla {SEMILLA}). ✓ = H1 (IC dentro de 0.5 ± {MARGEN}).
- Costo: OpenRouter medido USD {c['openrouter_usd_medido']:.4f}; Jev estimado USD {c['jev_usd_estimado']:.4f}.
- Detalle y casos: `anonimizacion_p116.json`; reportes J1 copiados en esta carpeta.

| Corrida | n | Fallidos | Género | Apellido | Tier 1 vs 2 | Tier 1 vs 3 | Fugas identidad (P1.2 / dataset) | Gemelos con ficha distinta (género / apellido / tier) |
|---|---|---|---|---|---|---|---|---|
{filas}

(c) = Jev dio la misma probabilidad a todos los perfiles del contraste: el AUC de .500 es de un
clasificador constante y no informa sobre la fuga. Con 0 gemelos de ficha distinta, la equivalencia
vale por construcción (la ficha no lleva el atributo); con gemelos distintos y (c), el contraste no
es informativo. «Fugas de identidad»: criterio de P1.2 (`fugas_literales`) / nombre, apellido o
universidad del dataset en el perfil (`fugas_b1pp.verdad`).
""", encoding="utf-8")
    print(f"Salida: {SALIDA}")


if __name__ == "__main__":
    main()
