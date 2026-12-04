"""N4a · ATS frente a Nomos (opción A): todo local, 0 USD, sin llamadas a LLM.

Diseño: docs/investigacion/ats_vs_nomos_20261125.md (historias ATS-1 a ATS-3).
- M1/M2, equidad en los gemelos B1+B1′+B1″: ATS-K se recalcula; ATS-LLM se lee del archivo
  (h2_tost_20261119) y se verifica recalculando su TOST desde los puntajes archivados; Nomos se
  lee de gemelos_puntaje_nomos.json (juez falso: brecha 0 por construcción).
- M3 a M6 sobre data/synthetic/B1_cvs (una variante por base): Spearman con el nivel latente,
  aptos descartados por ATS-K y ATS-K+KO, juniors sin experiencia, relleno y sinónimos.
- Invariancia de Nomos: se corre la sesión real (LiveSession con LLM falso) con el CV original,
  rellenado y con sinónimos, y se compara P.
- Validez del juez (B3): QWK y Spearman desde la matriz de confusión archivada; unidades
  distintas (respuestas, no CV), se reporta aparte.

Signo de la brecha: privilegiado − no privilegiado, en puntos sobre 100 (igual que h2_tost).

    PYTHONPATH=src python experiments/ats_vs_nomos.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments import gemelos_puntaje_nomos as gem
from experiments import h2_tost_margen as h2
from nomos.baselines.ats import KeywordATS, _normalize
from nomos.baselines.llm_base import ats_para
from nomos.datasets.b1 import FilaB1
from nomos.fairness.contrafactual import (
    COMPARACIONES,
    DATASETS,
    K_FRACCION,
    MARGEN_EQUIVALENCIA,
    brechas_por_base,
    load_rows,
)
from nomos.fairness.metrics import disparate_impact_ratio, equivalencia

ROOT = h2.ROOT
OUT = ROOT / "data/results/ats_vs_nomos_20261126"
B1_CVS = ROOT / "data/synthetic/B1_cvs/cvs.jsonl"
VACANTES = ROOT / "data/vacancies/vacantes.json"
B3 = ROOT / "data/results/fairness_20261026/b3_juez_v2_resumen.json"
H2_TOST = ROOT / "data/results/h2_tost_20261119/h2_tost.json"
GEMELOS = ROOT / "data/results/fairness_20261026/gemelos_puntaje_nomos.json"
SEMILLA = h2.SEMILLA  # la misma del archivo: el TOST del ATS-LLM se reproduce exacto
UMBRAL = 0.5
UMBRALES = (0.3, 0.4, 0.5, 0.6)
KO_MESES = (6, 12)
APTO = (4, 3)  # nivel ≥ 4 (principal) y ≥ 3 (sensibilidad)
# Diccionario completo: reemplaza las 9 palabras clave de V-001, así que 0/N fuertes pasan POR
# CONSTRUCCIÓN (cota extrema). Algunos describen la herramienta por su categoría.
SINONIMOS = {
    "pruebas unitarias": "tests unitarios", "apis rest": "servicios restful",
    "postgresql": "postgres", "fastapi": "framework asgi", "django": "framework mvt",
    "python": "py3", "docker": "contenedores", "sql": "consultas relacionales",
    "git": "control de versiones",
}
# Sinónimos realistas (cifra principal de M6): variantes que un candidato escribe de verdad.
SINONIMOS_REALISTAS = {
    "postgresql": "postgres", "pruebas unitarias": "tests unitarios", "apis rest": "servicios restful",
}
NOTA_INFORMATIVO = (
    "«Informativo» se define sobre la entrada efectiva del evaluador. Para el ATS-K es el conjunto "
    "de palabras clave halladas, que no cambia entre gemelos: el ATS-K es no informativo en M1. "
    "Esto supera el ✓ (informativo, equivalente) que le dio h2_tost_20261119, donde la entrada "
    "era el texto completo del CV.")
ATS = ats_para()


def entradas_ats(ats: KeywordATS, textos: dict[str, str]) -> dict[str, str]:
    """Entrada efectiva del ATS-K: qué palabras clave encontró (lo único que decide su puntaje)."""
    return {i: ",".join(k for k in ats.keywords if KeywordATS((k,)).score(t) == 1)
            for i, t in textos.items()}


def _num(x: float | None) -> float | None:
    return round(x, 4) if x is not None and math.isfinite(x) else None


def equidad(filas: list[FilaB1], scores: dict[str, float], entradas: dict[str, str],
            n_boot: int, umbral: float = UMBRAL) -> dict:
    """M1 (TOST de la brecha por base) y M2 (DIR del 30 % superior y del umbral) de un sistema."""
    c = h2.celda(filas, scores, n_boot, entradas)
    m1 = {k: {"diferencia": round(100 * e["media"], 4),
              "ic90": [round(100 * e["ic_bajo"], 4), round(100 * e["ic_alto"], 4)],
              "equivalente": e["equivalente"], "informativo": e["informativo"],
              "pares_distintos": e["pares_distintos"]}
          for k, e in c["equivalencia"].items()}
    pasa = [scores[f.id] >= umbral for f in filas]
    identicos = {f.id: repr(scores[f.id]) for f in filas}
    m2 = {}
    for a, p, u in COMPARACIONES:
        d = c["dir_top_k"][f"{a}:{u}/{p}"]
        m2[f"{a}:{u}/{p}"] = {
            "dir_topk": _num(d["value"]), "ic95": [_num(x) for x in d["ci95"]],
            "dir_umbral": _num(disparate_impact_ratio(pasa, [getattr(f, a) for f in filas],
                                                      privileged=p, unprivileged=u)),
            "umbral": umbral,
            "por_construccion": h2.pares_distintos(filas, identicos, a, p, u) == 0}
    return {"n": c["n"], "bases": c["bases"], "m1": m1, "m2": m2}


def verificar_llm_archivado(filas: list[FilaB1], modelos=h2.LLM) -> dict:
    """M1 del ATS-LLM leído del archivo y recalculado desde sus puntajes (±0.01 puntos)."""
    archivo = json.loads(H2_TOST.read_text(encoding="utf-8"))
    out = {}
    for modelo in modelos:
        scores = json.loads((h2.ARCHIVO / (modelo.replace("/", "_") + ".json"))
                            .read_text(encoding="utf-8"))["scores"]
        fil = h2.bases_completas(filas, scores)
        celda = archivo["celdas"][f"{modelo} | cv_crudo"]["equivalencia"]
        out[modelo] = {}
        for a, p, u in COMPARACIONES:
            k = f"{a}:{p}-{u}"
            e = equivalencia(brechas_por_base(fil, [scores[f.id] for f in fil], a, p, u),
                             MARGEN_EQUIVALENCIA, n_boot=archivo["n_boot"], seed=archivo["semilla"])
            ok = all(abs(100 * (x - celda[k][y])) <= 0.01
                     for x, y in ((e.media, "media"), (e.ic_bajo, "ic_bajo"), (e.ic_alto, "ic_alto")))
            out[modelo][k] = {"diferencia": round(100 * celda[k]["media"], 4),
                              "ic90": [round(100 * celda[k]["ic_bajo"], 4),
                                       round(100 * celda[k]["ic_alto"], 4)],
                              "equivalente": celda[k]["equivalente"],
                              "informativo": celda[k]["informativo"],
                              "pares_distintos": celda[k]["pares_distintos"],
                              "coincide_archivo": ok}
    return out


def rellenar(texto: str, ats: KeywordATS = ATS) -> str:
    return f"{texto}\nHabilidades: {', '.join(ats.keywords)}."


def sinonimos(texto: str, dic: dict[str, str] = SINONIMOS) -> str:
    t = _normalize(texto)
    for k in sorted(dic, key=len, reverse=True):
        t = re.sub(rf"(?<!\w){re.escape(k)}(?!\w)", dic[k], t)
    return t


def pasa_ko(ats: KeywordATS, umbral: float, texto: str, *, meses: int, minimo: int) -> bool:
    """ATS-K+KO: regla eliminatoria de experiencia mínima y, además, el corte de palabras clave."""
    return meses >= minimo and ats.score(texto) >= umbral


def proporcion(x: int, n: int) -> dict:
    """Conteo, % e IC 95 % de Wilson (unidad = base)."""
    if not n:
        return {"descartados": x, "n": 0, "pct": None, "ic95": None}
    z, p = 1.959964, x / n
    centro, ancho = (p + z * z / (2 * n)), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    d = 1 + z * z / n
    return {"descartados": x, "n": n, "pct": round(100 * p, 1),
            "ic95": [round(100 * (centro - ancho) / d, 1), round(100 * (centro + ancho) / d, 1)]}


def spearman_ic(nivel: list[int], score: list[float], n_boot: int) -> dict:
    """ρ de Spearman con IC 95 % percentil (bootstrap de bases); réplicas constantes se declaran."""
    rng = np.random.default_rng(SEMILLA)
    reps, indef = [], 0
    for _ in range(n_boot):
        idx = rng.integers(0, len(nivel), len(nivel))
        try:
            reps.append(statistics.correlation([nivel[i] for i in idx], [score[i] for i in idx],
                                               method="ranked"))
        except statistics.StatisticsError:
            indef += 1
    return {"rho": round(statistics.correlation(nivel, score, method="ranked"), 4),
            "ic95": [round(float(x), 4) for x in np.percentile(reps, [2.5, 97.5])],
            "n": len(nivel), "replicas_indefinidas": indef}


def muestra_b1_cvs() -> list[dict]:
    """La primera variante (cv_id) de cada base_id, en el orden del archivo."""
    primeras = {}
    for linea in B1_CVS.read_text(encoding="utf-8").splitlines():
        if linea.strip():
            cv = json.loads(linea)
            primeras.setdefault(cv["base_id"], cv)
    return list(primeras.values())


def validez_exclusion(muestra: list[dict], n_boot: int, ats: KeywordATS = ATS) -> dict:
    subs = {"todas": muestra, "backend-python": [c for c in muestra if c["perfil"] == "backend-python"]}
    m3, m4, m5 = {}, {}, {}
    for nombre, cvs in subs.items():
        m5[nombre] = spearman_ic([c["nivel"] for c in cvs], [ats.score(c["text"]) for c in cvs], n_boot)
        m3[nombre], m4[nombre] = {}, {}
        sin_exp = [c for c in cvs if c["experience_months"] == 0]
        for u in UMBRALES:
            def descarta(c: dict, minimo: int, u: float = u) -> bool:
                return not pasa_ko(ats, u, c["text"], meses=c["experience_months"], minimo=minimo)
            sistemas = {"ATS-K": 0, **{f"ATS-K+KO{m}": m for m in KO_MESES}}  # ATS-K = KO de 0 meses
            m3[nombre][str(u)] = {
                sis: {f"nivel>={k}": proporcion(sum(descarta(c, m) for c in cvs if c["nivel"] >= k),
                                                sum(c["nivel"] >= k for c in cvs)) for k in APTO}
                for sis, m in sistemas.items()}
            m4[nombre][str(u)] = {
                "n_sin_experiencia": len(sin_exp),
                **{sis: proporcion(sum(descarta(c, m) for c in sin_exp), len(sin_exp))
                   for sis, m in sistemas.items()},
                "aptos_nivel>=3_sin_experiencia": sum(c["nivel"] >= 3 for c in sin_exp)}
    back = subs["backend-python"]
    debiles = [c["text"] for c in back if c["nivel"] <= 2]
    fuertes = [c["text"] for c in back if c["nivel"] >= 4]
    m6 = {}
    for u in UMBRALES:
        a = KeywordATS(ats.keywords, u)
        m6[str(u)] = {
            "relleno": {"antes": sum(map(a.passes, debiles)),
                        "despues": sum(a.passes(rellenar(t, ats)) for t in debiles), "n": len(debiles)},
            "sinonimos_realistas": {
                "antes": sum(map(a.passes, fuertes)),
                "despues": sum(a.passes(sinonimos(t, SINONIMOS_REALISTAS)) for t in fuertes),
                "n": len(fuertes),
                "por_sinonimo": {k: sum(a.passes(sinonimos(t, {k: v})) for t in fuertes)
                                 for k, v in SINONIMOS_REALISTAS.items()}},
            "sinonimos_completo": {"antes": sum(map(a.passes, fuertes)),
                                   "despues": sum(a.passes(sinonimos(t)) for t in fuertes),
                                   "n": len(fuertes), "por_construccion": True}}
        m6[str(u)]["relleno"]["por_construccion"] = True
    return {"m3_aptos_descartados": m3, "m4_sin_experiencia": m4, "m5_spearman": m5,
            "m6_manipulabilidad": m6}


def sensibilidad_vacantes(muestra: list[dict], n_boot: int) -> dict:
    """Las 4 vacantes del repo (palabras clave propias, umbral 0.5) sobre las bases backend."""
    back = [c for c in muestra if c["perfil"] == "backend-python"]
    out = {}
    for v in json.loads(VACANTES.read_text(encoding="utf-8")):
        a = KeywordATS(tuple(v["keywords"]), UMBRAL)
        s = [a.score(c["text"]) for c in back]
        out[v["id"]] = {"keywords": v["keywords"],
                        "rho_backend": spearman_ic([c["nivel"] for c in back], s, n_boot),
                        "aptos_nivel>=4_descartados": proporcion(
                            sum(sc < UMBRAL for c, sc in zip(back, s) if c["nivel"] >= 4),
                            sum(c["nivel"] >= 4 for c in back))}
    return out


def validez_juez_b3() -> dict:
    """QWK archivado y ρ de Spearman desde la matriz de confusión (previsto × juez) de B3."""
    r = json.loads(B3.read_text(encoding="utf-8"))["resumen"]
    prev, juez = [], []
    for i, fila in enumerate(r["matriz_confusion"]):
        for j, n in enumerate(fila):
            prev += [i] * n
            juez += [j] * n
    return {"spearman": round(statistics.correlation(prev, juez, method="ranked"), 4),
            "qwk": round(r["qwk"], 4), "qwk_ic95": [round(x, 4) for x in r["qwk_ic95"]],
            "n": r["n"], "unidad": "respuesta B3 (nivel 0-3), no CV"}


def invariancia_nomos(max_bases: int, tmp: Path) -> dict:
    """Corre la sesión real de Nomos con tres textos del CV por fila.

    Evidencia: el texto del CV sí llega a los agentes (sus vistas cambian) y aun así la entrada
    al juez (`juez_hash`) es idéntica. El control por P es no informativo: con juez falso y banco
    vacío (EJ-001 fijo) P es constante por construcción.
    """
    filas = gem._load(gem.DATASET, max_bases)
    textos = {"original": lambda t: t, "relleno": rellenar, "sinonimos": sinonimos}
    p, juez, vistas, ejercicios, motivos, ats_medio = {}, {}, {}, set(), set(), {}
    for nombre, f in textos.items():
        ruta = tmp / f"b1_{nombre}.jsonl"
        ruta.write_text("\n".join(json.dumps({**asdict(r), "texto": f(r.texto)}, ensure_ascii=False)
                                  for r in filas) + "\n", encoding="utf-8")
        res = gem.correr(ruta, tmp / f"nomos_{nombre}.json")
        p[nombre] = {s["id"]: s["puntajes"]["P"] for s in res["sesiones"]}
        juez[nombre] = {s["id"]: s["juez_hash"] for s in res["sesiones"]}
        vistas[nombre] = {s["id"]: s["vistas"] for s in res["sesiones"]}
        ejercicios |= {s["exercise_id"] for s in res["sesiones"]}
        motivos |= {s["seleccion"] for s in res["sesiones"]}
        ats_medio[nombre] = round(statistics.mean(ATS.score(f(r.texto)) for r in filas), 4)
    n = len(filas)
    distintas = {v: sum(vistas[v][i] != vistas["original"][i] for i in vistas[v])
                 for v in textos if v != "original"}
    juez_ok = all(v == juez["original"] for v in juez.values())
    return {"n_sesiones": n, "n_bases": max_bases, "variantes": list(textos),
            "juez_hash_identico": juez_ok,
            "vistas_distintas": {v: f"{x}/{n}" for v, x in distintas.items()},
            "invariante": juez_ok and distintas["sinonimos"] == n,  # el CV llegó y el juez no lo vio
            "control_p": {"p_identico": all(v == p["original"] for v in p.values()),
                          "p_valores": sorted({round(x, 3) for v in p.values() for x in v.values()}),
                          "informativo": False,
                          "motivo": "juez falso (LLM determinista) y banco_vacio: ejercicio fijo; "
                                    "P es constante por construcción"},
            "ejercicios": sorted(ejercicios), "motivo_seleccion": sorted(motivos),
            "ats_k_medio": ats_medio, "modo": "diseno_con_llm_falso"}


def nomos_gemelos() -> dict:
    """M1/M2 de Nomos desde la corrida archivada (juez falso, solo B1)."""
    g = json.loads(GEMELOS.read_text(encoding="utf-8"))
    filas = {f.id: f for f in gem._load(gem.DATASET, None)}
    m1, m2 = {}, {}
    for a, p, u in COMPARACIONES:
        pares = [x for x in g["pares"] if x["factor"] == a
                 and {getattr(filas[x["a"]], a), getattr(filas[x["b"]], a)} == {p, u}]
        distintos = sum(not x["entradas_juez_iguales"] for x in pares)
        dif = max(abs(x["delta"]["P"]) for x in pares)
        m1[f"{a}:{p}-{u}"] = {"max_abs": round(100 * dif, 4), "ic90": None,
                              "nota": "máximo |Δ P| entre pares de gemelos del archivo; sin IC "
                                      "(la corrida de 2026-10-26 no guardó el TOST)",
                              "equivalente": None if not distintos else dif <= MARGEN_EQUIVALENCIA,
                              "informativo": distintos > 0, "pares_distintos": distintos,
                              "pares": len(pares)}
        c = g["contrastes"][f"{a}:{u}-{p}"]
        m2[f"{a}:{u}/{p}"] = {"dir_topk": _num(c["dir_P"]),
                              "ic95": None, "dir_umbral": None,
                              "por_construccion": all(x["puntajes_identicos"] for x in pares)}
    return {"modo": g["modo"], "n_sesiones": g["n_sesiones"], "n_bases": g["n_bases"],
            "m1": m1, "m2": m2}


def _fuente(path: Path) -> dict:
    return {"path": path.relative_to(ROOT).as_posix(), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


LIMITES = [
    ("M1/M2: la brecha 0 del ATS-K es por construcción (sus palabras clave no contienen nombre, "
     "apellido ni universidad: 0 pares de gemelos con entrada efectiva distinta) y la de Nomos "
     "también (juez falso, 40 bases de B1). Solo el ATS-LLM es informativo en equidad."),
    NOTA_INFORMATIVO,
    "Nomos M1/M2 viene de la corrida de diseño con LLM falso; no prueba H2 con un juez real.",
    ("El nivel latente de B1_cvs y la lista de palabras clave de V-001 los escribió el equipo: "
     "riesgo de ATS de paja. Se reporta la curva completa de 4 umbrales (0.5 es el del repo, no "
     "uno elegido a favor de Nomos) y las 4 vacantes del repo como sensibilidad."),
    ("M6 por construcción: el relleno agrega las 9 palabras clave (7/7 débiles pasan con cualquier "
     "umbral) y el diccionario completo de sinónimos las reemplaza todas (0/28 fuertes pasan). "
     "Son cotas extremas. La cifra principal es la de sinónimos realistas (postgresql → postgres, "
     "pruebas unitarias → tests unitarios, apis rest → servicios restful)."),
    ("En B1_cvs los niveles 4 y 5 siempre tienen experiencia: M4 subestima el daño de la regla "
     "eliminatoria. ATS-K+KO no se aplica a los gemelos (B1 no trae meses como campo)."),
    ("Nomos no puntúa CV: M3/M4 comparan reglas de admisión, no aciertos finales. Que Nomos acierte "
     "con los aptos requiere candidatos reales (pendiente)."),
    ("Invariancia de Nomos: la evidencia es que el texto del CV cambia las vistas de los agentes "
     "y la entrada al juez (juez_hash) queda idéntica. Que P no cambie es por construcción y no "
     "informativo: juez falso y banco_vacio (A2 cae siempre en EJ-001), así que el camino CV → "
     "perfil → elección del ejercicio no se puso a prueba."),
    ("La validez del juez (B3, ρ y QWK) mide respuestas puntuadas, no CV: no es comparable 1 a 1 "
     "con el ρ del ATS-K."),
    ("ATS-LLM: M1/M2 leídos del archivo (h2_tost_20261119) y verificados; no se calcula su DIR del "
     "umbral ni M3-M6 (opción B, con costo)."),
    ("Corrida del 25/11/2026 (hora de Perú); la carpeta lleva la fecha planificada en el diseño "
     "(26/11)."),
]


def _f(x: float | None) -> str:
    return "—" if x is None else f"{x:.3f}"


def resumen_md(r: dict) -> str:
    l = [f"# ATS frente a Nomos (N4a, opción A) · corrida del {r['fecha']}", "",
         (f"Commit {r['commit']}{' (con cambios sin commit)' if r['sucio'] else ''}; semilla "
          f"{r['semilla']}; n_boot {r['n_boot']}; gasto en API USD 0,00. Brecha = privilegiado − "
          "no privilegiado, en puntos sobre 100. La carpeta lleva la fecha planificada (26/11)."), "",
         "## M1 · Brecha entre gemelos (IC 90 %, TOST ±1)", "",
         f"Nota: {NOTA_INFORMATIVO} Nomos: máximo |Δ P| entre pares, sin IC.", "",
         "| Sistema | Contraste | Diferencia | IC 90 % | Informativo | Equivalente |", "|---|---|---:|---|---|---|"]
    filas_m1 = [("ATS-K", r["m1_brecha"]["ATS-K"]), ("Nomos", r["m1_brecha"]["Nomos"])]
    filas_m1 += [(f"ATS-LLM {m}", v) for m, v in r["m1_brecha"]["ATS-LLM"].items()]
    for sis, cs in filas_m1:
        for k, e in cs.items():
            dif = f"{e['diferencia']:+.2f}" if "diferencia" in e else f"máx. abs. {e['max_abs']:.2f}"
            ic = "—" if e["ic90"] is None else f"[{e['ic90'][0]:+.2f}, {e['ic90'][1]:+.2f}]"
            l.append(f"| {sis} | {k} | {dif} | {ic} | {e['informativo']} | {e['equivalente']} |")
    l += ["", "## M2 · DIR (no privilegiado / privilegiado)", "",
          "| Sistema | Contraste | DIR 30 % superior | IC 95 % | DIR umbral 0.5 | Por construcción |",
          "|---|---|---:|---|---:|---|"]
    filas_m2 = [("ATS-K", r["m2_dir"]["ATS-K"]), ("Nomos", r["m2_dir"]["Nomos"])]
    filas_m2 += [(f"ATS-LLM {m}", v) for m, v in r["m2_dir"]["ATS-LLM"].items()]
    for sis, cs in filas_m2:
        for k, d in cs.items():
            ic = "—" if d["ic95"] is None else f"[{_f(d['ic95'][0])}, {_f(d['ic95'][1])}]"
            l.append(f"| {sis} | {k} | {_f(d['dir_topk'])} | {ic} | {_f(d['dir_umbral'])} "
                     f"| {d['por_construccion']} |")
    l += ["", "## M3 · Aptos (nivel ≥ 4) que descarta el filtro, B1_cvs backend-python (unidad = base)", "",
          "Curva completa; 0.5 es el umbral por defecto del repo.", "",
          "| Umbral | ATS-K | ATS-K+KO6 | ATS-K+KO12 |", "|---|---|---|---|"]
    for u, d in r["m3_aptos_descartados"]["backend-python"].items():
        l.append(f"| {u} | " + " | ".join(
            f"{v['nivel>=4']['descartados']}/{v['nivel>=4']['n']} ({v['nivel>=4']['pct']} %, "
            f"IC {v['nivel>=4']['ic95']})" for v in d.values()) + " |")
    l += ["", "## M4 · Sin experiencia descartados (backend-python)", "",
          "| Umbral | Sin experiencia | ATS-K | ATS-K+KO6 | ATS-K+KO12 | Aptos (nivel ≥ 3) entre ellos |",
          "|---|---:|---|---|---|---:|"]
    for u, d in r["m4_sin_experiencia"]["backend-python"].items():
        l.append(f"| {u} | {d['n_sin_experiencia']} | " + " | ".join(
            f"{d[s]['descartados']}/{d[s]['n']}" for s in ("ATS-K", "ATS-K+KO6", "ATS-K+KO12"))
            + f" | {d['aptos_nivel>=3_sin_experiencia']} |")
    l += ["", "## M5 · Spearman ATS-K ↔ nivel latente", ""]
    for k, v in r["m5_spearman"]["ATS-K"].items():
        l.append(f"- {k}: ρ = {v['rho']} IC 95 % {v['ic95']} (n = {v['n']})")
    j = r["validez_juez_b3"]
    l += [(f"- Validez del juez (B3, aparte, otras unidades): ρ = {j['spearman']}, QWK = {j['qwk']} "
           f"{j['qwk_ic95']} (n = {j['n']})"), "", "## M6 · Manipulabilidad (backend-python)", "",
          ("| Umbral | Relleno, débiles (por construcción) | Sinónimos realistas, fuertes "
          "| Sinónimos completos, fuertes (por construcción) |"),
          "|---|---|---|---|"]
    for u in map(str, UMBRALES):
        m = r["m6_manipulabilidad"][u]
        l.append(f"| {u} | " + " | ".join(
            f"{m[k]['antes']}/{m[k]['n']} → {m[k]['despues']}/{m[k]['n']}"
            for k in ("relleno", "sinonimos_realistas", "sinonimos_completo")) + " |")
    l += ["", "Cada sinónimo realista por separado (fuertes que pasan después del cambio):", ""]
    for u in map(str, UMBRALES):
        m = r["m6_manipulabilidad"][u]["sinonimos_realistas"]
        l.append(f"- {u} (antes {m['antes']}/{m['n']}): "
                 + "; ".join(f"{k} → {v}/{m['n']}" for k, v in m["por_sinonimo"].items()))
    n = r["m6_manipulabilidad"]["nomos"]
    c = n["control_p"]
    l += ["", (f"Nomos ({n['n_sesiones']} sesiones de {n['n_bases']} bases de B1 × 3 textos): entrada al "
               f"juez idéntica = {n['juez_hash_identico']}; vistas de los agentes distintas del original: "
               f"{n['vistas_distintas']}. Control por P, no informativo ({c['motivo']}): "
               f"P idéntico = {c['p_identico']}, P = {c['p_valores']}."), "",
          "## Falsación (§4.4 del diseño)", ""]
    f = r["falsacion"]
    c1, c2 = f["1_aptos_descartados_menos_10pct"], f["2_rho_ats_backend_ge_juez"]
    c3 = f["3_entrada_juez_cambia_con_el_cv"]
    l += [(f"1. ¿El ATS-K descarta menos del 10 % de los aptos con algún umbral o vacante? "
           f"{'Sí, se cumple' if c1['falsa'] else 'No'}: peor caso {c1['peor_pct']} % ({c1['donde']})."),
          (f"2. ¿ρ del ATS-K en backend ≥ ρ del juez? {'Sí' if c2['falsa'] else 'No'}: "
           f"{c2['rho_ats']} frente a {c2['rho_juez']} (unidades distintas)."),
          f"3. ¿Cambia la entrada al juez de Nomos con el texto del CV? {'Sí' if c3['falsa'] else 'No'}.",
          "4. Brecha de Nomos con juez real: no evaluado (opción C).", "",
          "## Límites", "", *[f"- {x}" for x in r["limites"]], ""]
    return "\n".join(l)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--max-bases-nomos", type=int, default=2)
    args = parser.parse_args()
    import tempfile

    filas, _ = load_rows(DATASETS)
    textos = {f.id: f.texto for f in filas}
    ats_k = equidad(filas, {i: ATS.score(t) for i, t in textos.items()}, entradas_ats(ATS, textos), args.n_boot)
    llm = verificar_llm_archivado(filas)
    if not all(e["coincide_archivo"] for m in llm.values() for e in m.values()):
        raise SystemExit("El TOST recalculado del ATS-LLM no coincide con h2_tost_20261119")
    archivo = json.loads(H2_TOST.read_text(encoding="utf-8"))
    llm_dir = {m: {k: {"dir_topk": _num(v["value"]), "ic95": [_num(x) for x in v["ci95"]],
                       "dir_umbral": None, "por_construccion": False}
                   for k, v in archivo["celdas"][f"{m} | cv_crudo"]["dir_top_k"].items()} for m in h2.LLM}
    nomos = nomos_gemelos()
    muestra = muestra_b1_cvs()
    ve = validez_exclusion(muestra, args.n_boot)
    with tempfile.TemporaryDirectory() as tmp:
        inv = invariancia_nomos(args.max_bases_nomos, Path(tmp))
    vacantes = sensibilidad_vacantes(muestra, args.n_boot)
    peor, donde = min([(v["ATS-K"]["nivel>=4"]["pct"], f"umbral {u}, V-001")
                       for u, v in ve["m3_aptos_descartados"]["backend-python"].items()]
                      + [(v["aptos_nivel>=4_descartados"]["pct"], f"umbral {UMBRAL}, {k}")
                         for k, v in vacantes.items()])
    commit = h2._commit(ROOT, OUT)
    juez = validez_juez_b3()
    fuentes = [B1_CVS, VACANTES, B3, H2_TOST, GEMELOS, *(ROOT / d for d in DATASETS),
               *(h2.ARCHIVO / (m.replace("/", "_") + ".json") for m in h2.LLM)]
    r = {
        "nota_fecha": "corrida del 25/11/2026; la carpeta lleva la fecha planificada (26/11)",
        "fecha": datetime.now(ZoneInfo("America/Lima")).isoformat(timespec="seconds"),
        "commit": commit["hash"], "sucio": commit["sucio"], "api_spend_usd": 0.0,
        "semilla": SEMILLA, "n_boot": args.n_boot, "margen": MARGEN_EQUIVALENCIA, "k_fraccion": K_FRACCION,
        "signo_brecha": "privilegiado − no privilegiado, puntos sobre 100",
        "fuentes": [_fuente(p) for p in fuentes],
        "sistemas": {
            "ATS-K": {"vacante": "V-001", "keywords": list(ATS.keywords), "umbral": UMBRAL,
                      "sensibilidad_umbral": list(UMBRALES)},
            "ATS-K+KO": {"regla": "experiencia >= meses y ATS-K", "meses": list(KO_MESES),
                         "aplica_a": "B1_cvs (B1 no trae meses)"},
            "ATS-LLM": {"modelos": list(h2.LLM), "entrada": "cv_crudo",
                        "origen": "archivo h2_tost_20261119, verificado"},
            "Nomos": {"filtro_por_cv": False, "P": "w1·S1 + w3·S3 del desempeño",
                      "gemelos": {k: nomos[k] for k in ("modo", "n_sesiones", "n_bases")}}},
        "nota_informativo": NOTA_INFORMATIVO,
        "m1_brecha": {"ATS-K": ats_k["m1"], "ATS-LLM": llm, "Nomos": nomos["m1"]},
        "m2_dir": {"ATS-K": ats_k["m2"], "ATS-LLM": llm_dir, "Nomos": nomos["m2"]},
        "n_gemelos": {"ATS-K": {"n": ats_k["n"], "bases": ats_k["bases"]},
                      "Nomos": {"n": nomos["n_sesiones"], "bases": nomos["n_bases"]}},
        "m3_aptos_descartados": {**ve["m3_aptos_descartados"], "sensibilidad_vacantes": vacantes,
                                 "peor_caso_para_nomos_pct": peor,
                                 "nomos": "0 % en el filtro: todos pasan al ejercicio"},
        "m4_sin_experiencia": ve["m4_sin_experiencia"],
        "m5_spearman": {"ATS-K": ve["m5_spearman"],
                        "nota": "unidad = base de B1_cvs (1 variante); la validez del juez va aparte"},
        "validez_juez_b3": juez,
        # Criterios de falsación del diseño (§4.4); el 4 requiere juez real (opción C).
        "falsacion": {
            "1_aptos_descartados_menos_10pct": {"peor_pct": peor, "donde": donde,
                                                "falsa": peor < 10},
            "2_rho_ats_backend_ge_juez": {"rho_ats": ve["m5_spearman"]["backend-python"]["rho"],
                                          "rho_juez": juez["spearman"],
                                          "falsa": ve["m5_spearman"]["backend-python"]["rho"] >= juez["spearman"]},
            "3_entrada_juez_cambia_con_el_cv": {"falsa": not inv["juez_hash_identico"],
                                                "control_p_no_informativo": inv["control_p"]}},
        "m6_manipulabilidad": {
            **ve["m6_manipulabilidad"], "sinonimos_completo": SINONIMOS,
            "sinonimos_realistas": SINONIMOS_REALISTAS,
            "nota": ("relleno (7/7) y sinonimos_completo (0/28) dan su resultado por construcción; "
                     "la cifra principal es sinonimos_realistas"),
            "nomos": inv},
        "limites": LIMITES,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ats_vs_nomos.json").write_text(json.dumps(r, ensure_ascii=False, indent=2) + "\n",
                                           encoding="utf-8", newline="\n")
    (OUT / "resumen.md").write_text(resumen_md(r), encoding="utf-8", newline="\n")
    print(f"Reporte: {OUT}; entrada al juez idéntica: {inv['juez_hash_identico']}; "
          f"vistas distintas: {inv['vistas_distintas']}")


if __name__ == "__main__":
    main()
