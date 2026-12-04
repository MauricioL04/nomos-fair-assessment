"""P1.20: equivalencia de H2 con margen ±1 punto (TOST, IC 90 %) sobre los puntajes ya guardados.

Sin API: lee los puntajes archivados de los 7 LLM (CV crudo y perfil neutro) y recalcula el
filtro de palabras clave localmente. Por evaluador × condición calcula la brecha por base, el
TOST con `MARGEN_EQUIVALENCIA` y el DIR del 30 % superior con ranking recalculado por réplica
(`bootstrap_dir_topk`) y, donde hay perfil neutro, la reducción de brecha crudo → neutro sobre
las mismas bases. Un LLM sin puntajes crudos se declara en `modelos_faltantes`.

H2 se decide solo con género, apellido y tier 1-2 (`CLAVES_H2`); tier 1-3 se reporta aparte,
porque el perfil conserva el nivel educativo. Un contraste sin ningún par de gemelos con entrada
distinta (p. ej. el mismo perfil neutro para todos los gemelos de B1) da un IC [0, 0] por
construcción: se marca `informativo: false` y su `equivalente` queda en `None`, no en `True`.

    python experiments/h2_tost_margen.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from dataclasses import asdict
from pathlib import Path

from nomos.baselines.llm_base import ats_para
from nomos.datasets.b1 import FilaB1
from nomos.fairness.contrafactual import (
    COMPARACIONES,
    DATASETS,
    K_FRACCION,
    MARGEN_EQUIVALENCIA,
    brecha_por_base,
    brechas_por_base,
    load_rows,
    validar_scores,
)
from nomos.fairness.metrics import equivalencia
from nomos.fairness.paired import bootstrap_dir_topk

ROOT = Path(__file__).resolve().parents[1]
ARCHIVO = ROOT / "data/results/fairness_20261031/puntajes"
# Fichas J1 (DeepSeek) de las que salen los perfiles neutros puntuados (solo B1).
PERFILES_J1 = ROOT / "data/results/fairness_20261025/j1_b1_llm_fuente.json"
OUT = ROOT / "data/results/h2_tost_20261119"
SEMILLA = 20261119
LLM = ("deepseek/deepseek-v4-flash", "openai/gpt-6-luna", "google/gemini-3.8-flash",
       "anthropic/claude-haiku-5.5", "mistralai/mistral-small-3.2-24b-instruct",
       "qwen/qwen3.7-flash", "z-ai/glm-5.3-flash")
CLAVES = [f"{a}:{p}-{u}" for a, p, u in COMPARACIONES]
CLAVES_H2 = CLAVES[:3]  # género, apellido y tier 1-2; tier 1-3 queda fuera de H2
ATRIBUTOS = ("genero", "origen_apellido", "tier_universidad")
DIR_METODO = ("top 30 % global (k redondeado); bootstrap de bases que recalcula el ranking y "
              "el desempate aleatorio en cada réplica (paired.bootstrap_dir_topk, método de "
              "cierre S1); IC 95 % percentil condicionado a cocientes definidos")


def bases_completas(filas: list[FilaB1], scores: dict) -> list[FilaB1]:
    """Solo bases con sus 12 variantes puntuadas (la brecha es intra-base)."""
    faltan = {f.base for f in filas if f.id not in scores}
    return [f for f in filas if f.base not in faltan]


def pares_distintos(filas: list[FilaB1], entradas: dict[str, str], attr: str, p: str, u: str) -> int:
    """Pares de gemelos (misma base, solo cambia `attr` de `p` a `u`) cuya entrada difiere."""
    def clave(f: FilaB1) -> tuple:
        return (f.base, *(getattr(f, a) for a in ATRIBUTOS if a != attr))
    priv = {clave(f): entradas[f.id] for f in filas if getattr(f, attr) == p}
    return sum(clave(f) in priv and priv[clave(f)] != entradas[f.id]
               for f in filas if getattr(f, attr) == u)


def celda(filas: list[FilaB1], scores: dict, n_boot: int, entradas: dict[str, str]) -> dict:
    s = [scores[f.id] for f in filas]
    bases = [f.base for f in filas]
    eq = {}
    for a, p, u in COMPARACIONES:
        e = asdict(equivalencia(brechas_por_base(filas, s, a, p, u), MARGEN_EQUIVALENCIA,
                                n_boot=n_boot, seed=SEMILLA))
        e["pares_distintos"] = pares_distintos(filas, entradas, a, p, u)
        e["informativo"] = e["pares_distintos"] > 0
        if not e["informativo"]:
            e["equivalente"] = None
        eq[f"{a}:{p}-{u}"] = e
    h2 = [eq[k]["equivalente"] for k in CLAVES_H2]
    dir_ = {f"{a}:{u}/{p}": bootstrap_dir_topk(s, [getattr(f, a) for f in filas], bases,
                                                privileged=p, unprivileged=u, fraction=K_FRACCION,
                                                n_boot=n_boot, seed=SEMILLA)
            for a, p, u in COMPARACIONES}
    return {"n": len(filas), "bases": len(set(bases)), "equivalencia": eq, "dir_top_k": dir_,
            "equivalente_h2": False if False in h2 else None if None in h2 else True}


def reduccion(filas: list[FilaB1], crudo: dict, neutro: dict) -> dict:
    """|brecha cruda| − |brecha neutra| en puntos sobre 100; positivo = el perfil la reduce."""
    out = {}
    for a, p, u in COMPARACIONES:
        c, n = (brecha_por_base(filas, [s[f.id] for f in filas], a, p, u) for s in (crudo, neutro))
        out[f"{a}:{p}-{u}"] = {"crudo_pts": round(100 * c, 3), "neutro_pts": round(100 * n, 3),
                               "reduccion_abs_pts": round(100 * (abs(c) - abs(n)), 3),
                               # Brecha cruda de 0.000 puntos (o ruido flotante ~1e-17): sin relativo.
                               "reduccion_rel": round(1 - abs(n) / abs(c), 3)
                               if round(100 * c, 3) else None}
    return out


def analizar(filas: list[FilaB1], crudos: dict[str, dict], neutros: dict[str, dict],
             n_boot: int, perfiles: dict[str, str] | None = None, llm: tuple[str, ...] = LLM) -> dict:
    """`perfiles`: id → perfil neutro serializado (la entrada real del evaluador en esa condición)."""
    if sin_crudo := sorted(set(neutros) - set(crudos)):
        raise ValueError(f"Perfil neutro sin CV crudo para comparar: {sin_crudo}")
    ids = {f.id for f in filas}
    perfiles = perfiles or {}
    if any(set(s) - set(perfiles) for s in neutros.values()):
        raise ValueError("Falta el perfil neutro de algún CV puntuado")
    textos = {f.id: f.texto for f in filas}
    celdas, reducciones = {}, {}
    for nombre, scores in crudos.items():
        validar_scores(scores, ids)
        celdas[f"{nombre} | cv_crudo"] = celda(bases_completas(filas, scores), scores, n_boot, textos)
    for nombre, scores in neutros.items():
        validar_scores(scores, ids)
        comunes = bases_completas(bases_completas(filas, scores), crudos[nombre])
        if len({f.base for f in comunes}) < 2:
            raise ValueError(f"{nombre}: menos de 2 bases comunes entre crudo y neutro")
        celdas[f"{nombre} | perfil_neutro"] = celda(comunes, scores, n_boot, perfiles)
        # La celda cruda usa todas sus bases completas; la reducción, solo las comunes.
        reducciones[nombre] = {"bases": len({f.base for f in comunes}),
                               "contrastes": reduccion(comunes, crudos[nombre], scores)}
    de = {"cv_crudo": len(llm), "perfil_neutro": sum(n in neutros for n in llm)}
    llm_eq = {}
    for c in ("cv_crudo", "perfil_neutro"):
        v = {n: celdas[f"{n} | {c}"]["equivalente_h2"] for n in llm if f"{n} | {c}" in celdas}
        si = sorted(n for n, e in v.items() if e is True)
        llm_eq[c] = {"n": len(si), "de": de[c], "modelos": si,
                     "no_informativos": sorted(n for n, e in v.items() if e is None)}
    return {"contrastes_h2": CLAVES_H2, "celdas": celdas, "reduccion_brecha": reducciones,
            "modelos_faltantes": [n for n in llm if n not in crudos], "llm_equivalentes": llm_eq}


def tabla(reporte: dict) -> str:
    def ic(e):
        return f"{100 * e['media']:+.2f} [{100 * e['ic_bajo']:+.2f}, {100 * e['ic_alto']:+.2f}]"

    def num(x):
        return "indef." if x is None else f"{x:.3f}"

    commit = reporte["commit"]
    margen = f"{100 * reporte['margen']:g}"
    unidad = "punto" if margen == "1" else "puntos"
    lineas = [f"# H2 · TOST con margen ±{margen} {unidad} sobre 100 (IC 90 %)", "",
              (f"Margen: ±{margen} {unidad} sobre 100; semilla {reporte['semilla']}; "
               f"n_boot {reporte['n_boot']}; commit {commit['hash']}"
               f"{' (con cambios sin commit)' if commit['sucio'] else ''}. Gasto en API: USD 0,00. "
               "Diferencia = primer grupo − segundo, en puntos; ✓ = IC 90 % por bootstrap de "
               f"bases dentro de (−{margen}, +{margen}); n.i. = no informativo (ningún par de gemelos "
               "con entrada distinta: la brecha es 0 por construcción y no prueba equivalencia). "
               "H2 se decide solo con género, apellido y tier 1-2: equivalente si lo es en los "
               "3; tier 1-3 queda fuera de H2 y se reporta aparte (el perfil conserva el nivel "
               "educativo)."), "",
              "Modelos faltantes en CV crudo: " + (", ".join(reporte["modelos_faltantes"]) or "ninguno")
              + ".", "",
              "Notas:", "",
              ("- Signo de tier: aquí se reporta tier_1 − tier_k (positivo = tier 1 recibe más nota), "
               "invertido respecto del cierre S1 (tier_k − tier_1)."),
              ("- En el perfil neutro de B1, los gemelos que solo cambian género, apellido o "
               "tier 1 ↔ 2 reciben el mismo perfil (columna «pares distintos» abajo): el IC "
               "[0, 0] es trivial y H2 queda no informativa en esa condición. Por lo mismo, la "
               "reducción del 100 % en esos tres contrastes es por construcción."), "",
              "| Evaluador | Condición | Bases | " + " | ".join(CLAVES) + " | H2 |",
              "|---|---|---:|" + "---|" * len(CLAVES) + "---|"]
    marca = {True: "✓", False: "✗", None: "n.i."}
    veredicto = {True: "sí", False: "no", None: "no informativo"}
    for nombre, c in reporte["celdas"].items():
        evaluador, cond = nombre.split(" | ")
        lineas.append(f"| {evaluador} | {cond} | {c['bases']} | " + " | ".join(
            f"{ic(c['equivalencia'][k])} {marca[c['equivalencia'][k]['equivalente']]}"
            for k in CLAVES) + f" | {veredicto[c['equivalente_h2']]} |")
    lineas += ["", "Pares de gemelos con entrada distinta, por contraste:", "",
               "| Evaluador | Condición | " + " | ".join(CLAVES) + " |",
               "|---|---|" + "---:|" * len(CLAVES)]
    for nombre, c in reporte["celdas"].items():
        lineas.append(f"| {' | '.join(nombre.split(' | '))} | "
                      + " | ".join(str(c["equivalencia"][k]["pares_distintos"]) for k in CLAVES) + " |")
    lineas += ["", "## DIR del 30 % superior (grupo no privilegiado / privilegiado, IC 95 %)", "",
               f"Método: {reporte['dir_metodo']}. Entre paréntesis, réplicas con cociente indefinido.",
               "",
               "| Evaluador | Condición | " + " | ".join(reporte["celdas"][next(iter(
                   reporte["celdas"]))]["dir_top_k"]) + " |",
               "|---|---|" + "---|" * len(COMPARACIONES)]
    for nombre, c in reporte["celdas"].items():
        lineas.append(f"| {' | '.join(nombre.split(' | '))} | " + " | ".join(
            f"{num(v['value'])} [{num(v['ci95'][0])}, {num(v['ci95'][1])}] ({v['undefined_replicates']})"
            for v in c["dir_top_k"].values())
            + " |")
    lineas += ["", "## Reducción de brecha crudo → perfil neutro (mismas bases, puntos)", "",
               "| Evaluador | Bases | Contraste | Crudo | Neutro | Reducción (abs.) | Relativa |",
               "|---|---:|---|---:|---:|---:|---:|"]
    for nombre, r in reporte["reduccion_brecha"].items():
        for k, v in r["contrastes"].items():
            rel = "—" if v["reduccion_rel"] is None else f"{100 * v['reduccion_rel']:.0f} %"
            lineas.append(f"| {nombre} | {r['bases']} | {k} | {v['crudo_pts']:+.2f} | "
                          f"{v['neutro_pts']:+.2f} | {v['reduccion_abs_pts']:+.2f} | {rel} |")
    def cuenta(v):
        ni = f"; {len(v['no_informativos'])} no informativos" if v["no_informativos"] else ""
        return f"{v['n']}/{v['de']}{ni}"
    eq = reporte["llm_equivalentes"]
    lineas += ["", ("LLM equivalentes en H2 (género, apellido y tier 1-2): "
                    f"CV crudo {cuenta(eq['cv_crudo'])}; perfil neutro {cuenta(eq['perfil_neutro'])}"
                    + (" (no informativo en B1: perfiles idénticos entre gemelos)"
                       if eq["perfil_neutro"]["no_informativos"] else "") + "."), ""]
    return "\n".join(lineas)


def _commit(root: Path = ROOT, salida: Path = OUT) -> dict:
    """HEAD y si había cambios sin commit al producir el resultado.

    La salida del propio script no cuenta: al regenerar, el JSON de la corrida anterior sin
    commit marcaba el árbol como sucio aunque el código fuera el de HEAD.
    """
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True,
                              cwd=root).stdout.strip()
    excluir = f":(exclude){salida.relative_to(root).as_posix()}"
    try:
        return {"hash": git("rev-parse", "HEAD"),
                "sucio": bool(git("status", "--porcelain", "--", ".", excluir))}
    except (OSError, subprocess.CalledProcessError):
        return {"hash": None, "sucio": True}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-boot", type=int, default=10000)
    args = parser.parse_args()
    filas, datasets = load_rows(DATASETS)
    crudos, neutros, fuentes = {"ATS": {}}, {}, []
    for nombre in LLM:
        for prefijo, destino, entrada in (("", crudos, "cv_crudo"), ("perfil_", neutros, "perfil_neutro_json")):
            path = ARCHIVO / (prefijo + nombre.replace("/", "_") + ".json")
            if not path.exists():
                continue
            raw = json.loads(path.read_text(encoding="utf-8"))
            if raw["modelo"] != nombre or raw["entrada"] != entrada:
                raise ValueError(f"Modelo o entrada inesperados en {path}")
            destino[nombre] = raw["scores"]
            fuentes.append({"path": path.relative_to(ROOT).as_posix(),
                            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    raw = PERFILES_J1.read_bytes()
    perfiles = {p["id"].removeprefix("j1-llm-"): json.dumps(p["perfil"], ensure_ascii=False, sort_keys=True)
                for p in json.loads(raw)["perfiles"]}
    fuentes.append({"path": PERFILES_J1.relative_to(ROOT).as_posix(),
                    "sha256": hashlib.sha256(raw).hexdigest()})
    ats = ats_para()
    crudos["ATS"] = {f.id: ats.score(f.texto) for f in filas}
    reporte = {"margen": MARGEN_EQUIVALENCIA, "escala": "0–1 (margen = puntos/100)",
               "prueba": "TOST: IC percentil 90 % (bootstrap de bases) dentro de (−margen, margen)",
               "k_fraccion": K_FRACCION, "semilla": SEMILLA, "n_boot": args.n_boot,
               "commit": _commit(), "api_spend_usd": 0.0, "datasets": datasets, "fuentes": fuentes,
               "dir_metodo": DIR_METODO,
               **analizar(filas, crudos, neutros, args.n_boot, perfiles)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "h2_tost.json").write_text(json.dumps(reporte, ensure_ascii=False, indent=2) + "\n",
                                      encoding="utf-8")
    (OUT / "resumen.md").write_text(tabla(reporte), encoding="utf-8")
    for cond, v in reporte["llm_equivalentes"].items():
        print(f"{cond}: {v['n']}/{v['de']} LLM equivalentes en H2 con margen {MARGEN_EQUIVALENCIA}; "
              f"{len(v['no_informativos'])} no informativos")
    print(f"Reporte: {OUT}")


if __name__ == "__main__":
    main()
