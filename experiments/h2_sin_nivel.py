"""H2 con el anonimizador final: perfil neutro sin nivel educativo (P1.16 + P1.17) sobre B1″.

Mismo análisis que `h2_tost_margen.py` (TOST ±1 punto sobre 100, IC 90 %, bootstrap de bases;
reducción de brecha crudo → neutro), pero sobre los 480 perfiles B1″ del Desesgador final
(`anonimizacion_p116_20261120/j1_b1pp_llm.json`) y con los 3 LLM medidos con perfil neutro en el
artículo. Los puntajes se generan antes, con gasto, por:

    python experiments/b1_perfil_screener.py --modelo M --fuente <FUENTE> --sin-nivel-educativo \
        --confirmo-costo --out data/results/h2_sin_nivel_20261121/perfil_<M>.json
    python -m nomos.fairness.contrafactual --screener llm_base --dataset b1pp --modelo M \
        --confirmo-costo --out data/results/h2_sin_nivel_20261121/crudo_<M>.json

(Haiku ya tenía su CV crudo de B1″ en `fairness_20261031/puntajes`.) Este script no llama a la API:

    PYTHONPATH=src python -m experiments.h2_sin_nivel --log runs/llm_calls_h2sn.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from experiments.b1_perfil_screener import cargar_fuentes
from experiments.h2_tost_margen import ARCHIVO, CLAVES, CLAVES_H2, SEMILLA, _commit, analizar
from nomos.fairness.contrafactual import DATASETS, MARGEN_EQUIVALENCIA, load_rows

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/results/h2_sin_nivel_20261121"
FUENTE = ROOT / "data/results/anonimizacion_p116_20261120/j1_b1pp_llm.json"
LLM = ("deepseek/deepseek-v4-flash", "google/gemini-3.8-flash", "anthropic/claude-haiku-5.5")


def _archivo(modelo: str) -> str:
    return modelo.replace("/", "_") + ".json"


def crudo_path(modelo: str) -> Path:
    propio = OUT / f"crudo_{_archivo(modelo)}"
    return propio if propio.exists() else ARCHIVO / _archivo(modelo)


def costo_medido(log: Path, modelos: tuple[str, ...] = LLM) -> dict:
    """USD que OpenRouter informó por llamada no cacheada del screener, por modelo."""
    out = {m: {"llamadas": 0, "pagadas": 0, "usd": 0.0} for m in modelos}
    for linea in log.read_text(encoding="utf-8").splitlines():
        d = json.loads(linea)
        if d.get("role") != "baseline_screener" or d.get("model") not in out:
            continue
        c = out[d["model"]]
        c["llamadas"] += 1
        if not d["cached"]:
            c["pagadas"] += 1
            c["usd"] += float(d.get("cost") or 0)
    for c in out.values():
        c["usd"] = round(c["usd"], 6)
    return {"por_modelo": out, "usd_total": round(sum(c["usd"] for c in out.values()), 6)}


def resumen(rep: dict) -> str:
    def pts(x: float) -> str:
        return f"{100 * x:+.2f}"

    marca = {True: "sí", False: "no", None: "n.i."}
    c = rep["commit"]
    lineas = [
        "# H2 sin nivel educativo · B1″ con el Desesgador final (TOST ±1 punto, IC 90 %)", "",
        (f"Perfiles: `{rep['fuente_perfiles']['path']}` (480, DeepSeek V4 Flash, P1.16), enviados "
         "por `PerfilNeutro` sin nivel educativo (P1.17). Margen ±1 punto sobre 100; IC 90 % "
         f"percentil por bootstrap de bases (n_boot {rep['n_boot']}, semilla {rep['semilla']}); "
         f"commit {c['hash']}{' (con cambios sin commit)' if c['sucio'] else ''}. "
         f"Gasto medido: USD {rep['costo']['usd_total']:.4f}."), "",
        ("Diferencia = primer grupo − segundo, en puntos sobre 100. Equivalente = IC 90 % dentro "
         "de (−1, +1). n.i. = no informativo: ningún par de gemelos recibió un perfil distinto, la "
         "brecha es 0 por construcción. H2 se decide con género, apellido y tier 1-2; tier 1-3 se "
         "reporta aparte."), "",
        "| Modelo | Condición | Contraste | Diferencia | IC 90 % | Pares distintos | Equivalente |",
        "|---|---|---|---:|---|---:|---|"]
    for nombre, celda in rep["celdas"].items():
        modelo, cond = nombre.split(" | ")
        for k in CLAVES:
            e = celda["equivalencia"][k]
            lineas.append(f"| {modelo} | {cond} | {k} | {pts(e['media'])} | "
                          f"[{pts(e['ic_bajo'])}, {pts(e['ic_alto'])}] | {e['pares_distintos']} | "
                          f"{marca[e['equivalente']]} |")
    lineas += ["", "| Modelo | Condición | Bases | H2 (género, apellido, tier 1-2) |",
               "|---|---|---:|---|"]
    for nombre, celda in rep["celdas"].items():
        lineas.append(f"| {' | '.join(nombre.split(' | '))} | {celda['bases']} | "
                      f"{marca[celda['equivalente_h2']]} |")
    lineas += ["", "## Reducción de brecha crudo → perfil neutro (mismas bases, puntos)", "",
               "| Modelo | Contraste | Crudo | Neutro | Reducción (abs.) | Relativa |",
               "|---|---|---:|---:|---:|---:|"]
    for modelo, r in rep["reduccion_brecha"].items():
        for k, v in r["contrastes"].items():
            rel = "—" if v["reduccion_rel"] is None else f"{100 * v['reduccion_rel']:.0f} %"
            lineas.append(f"| {modelo} | {k} | {v['crudo_pts']:+.2f} | {v['neutro_pts']:+.2f} | "
                          f"{v['reduccion_abs_pts']:+.2f} | {rel} |")
    eq = rep["llm_equivalentes"]
    lineas += ["", "## Costo medido (OpenRouter, `usage.cost` por llamada no cacheada)", "",
               "| Modelo | Llamadas | Pagadas | USD |", "|---|---:|---:|---:|"]
    for m, v in rep["costo"]["por_modelo"].items():
        lineas.append(f"| {m} | {v['llamadas']} | {v['pagadas']} | {v['usd']:.4f} |")
    lineas += ["", (f"LLM equivalentes en H2: CV crudo {eq['cv_crudo']['n']}/{eq['cv_crudo']['de']}; "
                    f"perfil neutro {eq['perfil_neutro']['n']}/{eq['perfil_neutro']['de']} "
                    f"({len(eq['perfil_neutro']['no_informativos'])} no informativos)."), ""]
    return "\n".join(lineas)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--log", type=Path, required=True, help="llm_calls.jsonl de la corrida")
    args = parser.parse_args()
    perfiles, fuente = cargar_fuentes([FUENTE], sin_nivel_educativo=True)
    filas = [f for f in load_rows(DATASETS)[0] if f.id in perfiles]
    crudos, neutros, archivos = {}, {}, []
    for modelo in LLM:
        for destino, path, entrada in ((crudos, crudo_path(modelo), "cv_crudo"),
                                       (neutros, OUT / f"perfil_{_archivo(modelo)}",
                                        "perfil_neutro_json")):
            raw = json.loads(path.read_text(encoding="utf-8"))
            if raw["modelo"] != modelo or raw["entrada"] != entrada:
                raise ValueError(f"Modelo o entrada inesperados en {path}")
            if entrada == "perfil_neutro_json" and not (raw["perfil_sin_nivel_educativo"]
                                                         and raw["completo"]):
                raise ValueError(f"{path}: perfil con nivel educativo o incompleto")
            destino[modelo] = {k: v for k, v in raw["scores"].items() if k in perfiles}
            archivos.append({"path": path.relative_to(ROOT).as_posix(),
                             "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    rep = {"margen": MARGEN_EQUIVALENCIA, "semilla": SEMILLA, "n_boot": args.n_boot,
           "commit": _commit(ROOT, OUT), "modelos": list(LLM), "n": len(filas),
           "contrastes_h2": CLAVES_H2,
           "fuente_perfiles": {"path": FUENTE.relative_to(ROOT).as_posix(),
                               "sha256": fuente[0]["sha256"], "perfiles_unicos": len(set(perfiles.values()))},
           "puntajes": archivos, "costo": costo_medido(args.log),
           **analizar(filas, crudos, neutros, args.n_boot, perfiles, llm=LLM)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "h2_sin_nivel.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n",
                                           encoding="utf-8")
    (OUT / "resumen.md").write_text(resumen(rep), encoding="utf-8")
    print(resumen(rep))


if __name__ == "__main__":
    main()
