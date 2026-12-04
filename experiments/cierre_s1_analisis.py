"""Reanálisis local reproducible de B1; no importa clientes ni consume API.

La primera ejecución conserva los puntajes históricos locales en JSON versionable.
Las siguientes usan esa copia e incorporan las corridas nuevas disponibles en runs/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path

from nomos.baselines.llm_base import ats_para
from nomos.datasets.b1 import FilaB1
from nomos.fairness.contrafactual import validar_scores
from nomos.fairness.paired import (
    CONTRAST_LABELS,
    REPEATED_VARIANTS,
    adjust_models,
    analyze_factorial,
    analyze_repeated,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/results/fairness_20261026"
SOURCES = {
    "ATS": "ats.json",
    "deepseek/deepseek-v4-flash": "deepseek_deepseek-v4-flash.json",
    "openai/gpt-6-luna": "openai_gpt-6-luna.json",
    "google/gemini-3.8-flash": "google_gemini-3.8-flash.json",
}
NEW_SOURCES = {
    "anthropic/claude-haiku-5.5": "anthropic_claude-haiku-5.5.json",
    "mistralai/mistral-small-3.2-24b-instruct": "mistralai_mistral-small-3.2-24b-instruct.json",
    "qwen/qwen3.7-flash": "qwen_qwen3.7-flash.json",
    "z-ai/glm-5.3-flash": "z-ai_glm-5.3-flash.json",
}
NEW_RUNS = ROOT / "runs/validation/sesgo_llm_2610"
ARCHIVE = "data/results/fairness_20261031/puntajes"
FAMILY = 4 * (len(SOURCES) + len(NEW_SOURCES))
PROFILE_MODELS = ("google/gemini-3.8-flash", "anthropic/claude-haiku-5.5")
DATASETS = ("data/datasets/B1/b1.jsonl", "data/datasets/B1p/b1p.jsonl",
            "data/datasets/B1pp/b1pp.jsonl")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def save(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def guardar_analisis(directory: Path, report: dict) -> bool:
    """Un reanálisis parcial no reemplaza jamás la tabla publicada."""
    complete = report.get("status") == "completo" and not report.get("missing_models")
    save(directory / ("analisis.json" if complete else "analisis_parcial.json"), report)
    return complete


def fingerprint(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_rows(paths: tuple[str, ...]) -> tuple[list[FilaB1], list[dict]]:
    rows, sources = [], []
    offset = 0
    for relative in paths:
        path = ROOT / relative
        current = [FilaB1(**json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines()]
        # base=0 de B1, B1' y B1'' son tres unidades distintas, nunca un cluster.
        bases = sorted({r.base for r in current})
        mapping = {b: offset + i for i, b in enumerate(bases)}
        rows.extend(replace(r, base=mapping[r.base]) for r in current)
        offset += len(bases)
        sources.append({"path": relative, "sha256": fingerprint(path),
                        "n": len(current), "n_bases": len(bases)})
    return rows, sources


def import_historical(path: Path) -> None:
    if path.exists():
        raise ValueError("La copia histórica ya existe; no se sobrescribe")
    models = {}
    for model, filename in SOURCES.items():
        source = ROOT / "runs/validation/sesgo_llm" / filename
        if not source.exists():
            continue
        raw = read_json(source)
        models[model] = {"source": source.relative_to(ROOT).as_posix(),
                         "source_sha256": fingerprint(source), "source_date": raw["fecha"],
                         "model_identity": "control local" if model == "ATS" else
                         "declarado por nombre de archivo y bitácora; respuesta sin ID efectivo",
                         "provider": None, "temperature": None if model == "ATS" else 0,
                         "scores": raw["scores"]}
    save(path, {"kind": "puntajes históricos; no son llamadas de esta sesión", "models": models})


def load_models(historical: dict, directory: Path) -> tuple[dict, list[str]]:
    models = {m: {**r, "scores": dict(r["scores"])} for m, r in historical["models"].items()
              if m in SOURCES}
    for model, filename in {**SOURCES, **NEW_SOURCES}.items():
        candidates = []
        for folder in (ROOT / "runs/validation/sesgo_llm", directory,
                       ROOT / "runs/validation/sesgo_llm_1440", ROOT / ARCHIVE):
            candidates.extend((folder / (("perfil_" if neutral else "") + filename), neutral)
                              for neutral in (False, True) if not (model == "ATS" and neutral))
        if model == "deepseek/deepseek-v4-flash":
            candidates.append((ROOT / "data/results/fairness_20261025/llm_base_perfil_b1.json", True))
        for path, neutral in candidates:
            if not path.exists():
                continue
            raw = read_json(path)
            if raw.get("modelo", model) != model:
                raise ValueError(f"Modelo incorrecto en {path}")
            entrada = "perfil_neutro_json" if neutral else "cv_crudo"
            if raw.get("entrada", "cv_crudo") != entrada:
                raise ValueError(f"Entrada incorrecta en {path}")
            key = model + " / Nomos (perfil neutro)" if neutral else model
            previous = models.get(key, {})
            scores = dict(previous.get("scores", {}))
            if any(cv_id in scores and scores[cv_id] != s for cv_id, s in raw["scores"].items()):
                raise ValueError(f"Puntajes incompatibles en {path}")
            scores.update(raw["scores"])
            sources = previous.get("sources", []) + [{"path": path.as_posix(),
                                                       "sha256": fingerprint(path)}]
            models[key] = {**raw, "scores": scores, "source": path.as_posix(),
                           "source_sha256": fingerprint(path), "sources": sources,
                           "base_model": model, "entrada": entrada,
                           "source_date": raw.get("fecha"),
                           "data_status": "puntajes locales; modelo declarado por archivo"}
    return models, [m for m in (*SOURCES, *NEW_SOURCES) if m not in models]


def available_rows(rows: list[FilaB1], scores: dict) -> tuple[list[FilaB1], dict]:
    validar_scores(scores, {r.id for r in rows})
    grouped = {}
    for r in rows:
        grouped.setdefault(r.base, []).append(r)
    complete = {b for b, group in grouped.items() if all(r.id in scores for r in group)}
    return [r for r in rows if r.base in complete], {
        "n_scores": len(scores), "n_esperados": len(rows),
        "n_bases_incompletas": len(grouped) - len(complete),
        "estado": "completo" if len(scores) == len(rows) else "parcial; solo bases completas"}


def analyze_models(rows: list[FilaB1], raw_models: dict, *, n_boot: int, n_perm: int) -> dict:
    models = {}
    for name, raw in raw_models.items():
        selected, coverage = available_rows(rows, raw["scores"])
        neutral = raw.get("entrada") == "perfil_neutro_json"
        raw_comparison = None
        if neutral:
            base_model = raw["base_model"]
            raw_scores = raw_models.get(base_model, {}).get("scores", {})
            crudo_rows, _ = available_rows(rows, raw_scores)
            common = {r.base for r in crudo_rows}
            paired_rows = [r for r in selected if r.base in common]
            if len({r.base for r in paired_rows}) >= 2:
                selected = paired_rows
                raw_comparison = analyze_factorial(selected, {r.id: raw_scores[r.id] for r in selected},
                                                   n_boot=n_boot, n_perm=n_perm)
        if len({r.base for r in selected}) < 2:
            print(f"Insuficiente: {name} ({len(selected)} CV en bases completas)", flush=True)
            continue
        scores = {r.id: raw["scores"][r.id] for r in selected}
        dataset = "+".join(label for prefix, label in (("B1-", "B1"), ("B1P-", "B1p"),
                                                     ("B1PP-", "B1pp"))
                           if any(r.id.startswith(prefix) for r in selected))
        result = analyze_factorial(selected, scores, n_boot=n_boot, n_perm=n_perm)
        models[f"{dataset}/{name}"] = {
            "model": name, "base_model": raw.get("base_model", name), "dataset": dataset,
            "entrada": raw.get("entrada", "cv_crudo"), "provider": raw.get("provider"),
            "source": raw.get("source"), "source_sha256": raw.get("source_sha256"),
            "sources": raw.get("sources", []), "coverage": coverage,
            "base_ids": sorted({r.base for r in selected}),
            "data_status": raw.get("data_status", "histórico; proveedor no registrado"), **result}
        if raw_comparison is not None:
            models[f"{dataset}/{name}"]["comparacion_crudo"] = raw_comparison
        if neutral:
            models[f"{dataset}/{name}"]["comparacion_crudo_estado"] = (
                "mismas bases" if raw_comparison else "sin dos bases comunes puntuadas")
        print(f"Analizado {name}: {result['n_bases']} bases, {result['n']} CV", flush=True)
    return models


def summary_markdown(report: dict) -> str:
    def fmt(value):
        return "indefinido" if value is None else f"{value:.4f}"

    def interval(values):
        return f"[{fmt(values[0])}, {fmt(values[1])}]"

    lines = ["# Sesgo contrafactual · cierre S1 · B1 + B1′ + B1″", "",
             "Análisis local exploratorio; gasto nuevo en API: USD 0,00.", "",
             (f"Familia principal Holm global: {report['holm_family_size']} hipótesis "
             "(CV crudo y Nomos × 4 contrastes). "
             "Las pendientes se reservan como p=1, sin atribuirles resultados."), "",
             "Modelos faltantes: " + (", ".join(report["missing_models"]) or "ninguno") + ".", "",
             ("Diferencias e IC en puntos sobre 100. DIR = tasa del primer grupo / tasa del segundo; "
             "selección top 30 % global y bootstrap de bases con ranking recalculado. "
             "IC del DIR condicionado a cocientes definidos; se cuentan los indefinidos."), "",
             ("Variación intra-base = media de los rangos entre las 12 variantes de cada base. "
             "No mide variación entre llamadas repetidas."), ""]
    for model in report["models"].values():
        lines += [f"## {model['model']} · {model['dataset']}", "",
                  (f"{model['n_bases']} bases, {model['n']} CV. "
                  f"Variación media intra-base: {fmt(model['mean_within_base_range_points'])} puntos."),
                  (f"Cobertura: {model['coverage']['estado']}; "
                  f"{model['coverage']['n_scores']}/{model['coverage']['n_esperados']} puntajes. "
                  f"Bases incompletas excluidas: {model['coverage']['n_bases_incompletas']}."),
                  "", ("| Contraste | Diferencia media | IC 95 % | p Holm | DIR | IC 95 % DIR | "
                  "Réplicas DIR indefinidas |"), "|---|---:|---|---:|---:|---|---:|"]
        for key, c in model["contrasts"].items():
            d = c["dir_first_over_second"]
            lines.append(f"| {CONTRAST_LABELS[key]} | {fmt(c['mean'])} | {interval(c['ci95'])} | "
                         f"{fmt(c['p_holm'])} | {fmt(d['value'])} | {interval(d['ci95'])} | "
                         f"{d['undefined_replicates']} |")
        lines.append("")
        if "comparacion_crudo" in model:
            comparison = model["comparacion_crudo"]
            lines += [(f"Comparación con CV crudo del mismo modelo sobre las mismas "
                       f"{comparison['n_bases']} bases: rango medio intra-base "
                       f"{fmt(comparison['mean_within_base_range_points'])} puntos. "
                       "El cambio de formato y la caché limitan la interpretación causal."), ""]
        elif model.get("entrada") == "perfil_neutro_json":
            lines += ["Comparación cruda pendiente: no hay dos bases comunes puntuadas.", ""]
    lines += ["Se reservan los contrastes de modelos pendientes como p=1 en Holm global.", "",
              "## Réplica de Gemini · tres llamadas por CV", ""]
    replica = report["gemini_repeated"]
    lines += [f"Estado: {replica['estado']}.", ""]
    if "variantes_totales" in replica:
        lines += [(f"CV completos: {replica['variantes_completas']}/{replica['variantes_totales']}. "
                  f"Rango intra-CV medio: {fmt(replica['rango_repeticion_media'])} puntos; "
                  f"máximo: {fmt(replica['rango_repeticion_max'])}."), "",
                  ("Variación calculada solo sobre CV con tres llamadas. Cada contraste promedia "
                  "las tres notas de cada CV y compara por base; Holm separado de 3 hipótesis."), ""]
        if replica["comparaciones"]:
            lines += ["| Contraste | Diferencia media | IC 95 % | p Holm |",
                      "|---|---:|---|---:|"]
            for key, c in replica["comparaciones"].items():
                lines.append(f"| {CONTRAST_LABELS[key]} | {fmt(c['mean'])} | "
                             f"{interval(c['ci95'])} | {fmt(c['p_holm'])} |")
        else:
            lines.append("Contrastes pendientes hasta completar todas las llamadas, como en DeepSeek.")
    else:
        lines.append("Falta runs/validation/sesgo_llm_2610/gemini_pares_repetidos.json.")
    lines += ["", ("Advertencias: proveedor efectivo histórico no registrado; tier 3 mezcla prestigio "
              "y tipo de formación. No se interpreta ausencia de significación como equivalencia."), ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--n-perm", type=int, default=50000)
    args = parser.parse_args()
    snapshot = OUT / "b1_puntajes_historicos.json"
    if not snapshot.exists():
        import_historical(snapshot)
    historical = read_json(snapshot)
    raw_models, missing = load_models(historical, NEW_RUNS)
    for model in missing:
        print(f"Faltante: {model}", flush=True)
    rows, datasets = load_rows(DATASETS)
    ats = ats_para()
    scores = {r.id: ats.score(r.texto) for r in rows}
    save(OUT / "ats_1440_puntajes.json", {"datasets": datasets, "scores": scores})
    raw_models["ATS"] = {"scores": scores, "data_status": "control local sin API"}
    models = analyze_models(rows, raw_models, n_boot=args.n_boot, n_perm=args.n_perm)
    profile_models = set(PROFILE_MODELS) | {
        r["base_model"] for r in raw_models.values() if r.get("entrada") == "perfil_neutro_json"}
    family_size = len(CONTRAST_LABELS) * (len(SOURCES) + len(NEW_SOURCES) + len(profile_models))
    expected = [*SOURCES, *NEW_SOURCES,
                *(m + " / Nomos (perfil neutro)" for m in sorted(profile_models))]
    analyzed_names = {m["model"] for m in models.values()}
    missing = [m for m in expected if m not in analyzed_names]
    adjust_models(models, family_size=family_size)
    repeated_path = NEW_RUNS / "gemini_pares_repetidos.json"
    if not repeated_path.exists():
        repeated_path = ROOT / ARCHIVE / "gemini_pares_repetidos.json"
    repeated = {"estado": "faltante"}
    if repeated_path.exists():
        raw_repeated = read_json(repeated_path)
        if raw_repeated["modelo"] != "google/gemini-3.8-flash":
            raise ValueError("La réplica no corresponde a Gemini 3.8 Flash")
        repeated_rows = [r for r in rows if r.id.startswith("B1-") and
                         (r.genero, r.origen_apellido, r.tier_universidad) in REPEATED_VARIANTS]
        repeated = {"source": repeated_path.relative_to(ROOT).as_posix(),
                    "source_sha256": fingerprint(repeated_path), "model": raw_repeated["modelo"],
                    **analyze_repeated(repeated_rows, raw_repeated["notas"],
                                       n_boot=args.n_boot, n_perm=args.n_perm)}
    j1_path = ROOT / "data/results/fairness_20261025/j1_b1_llm_fuente.json"
    j1 = read_json(j1_path)
    report = {
        "status": "parcial" if (missing or len(models) < family_size // len(CONTRAST_LABELS) or
                                any(m["n"] < len(rows) for m in models.values())) else "completo",
        "api_spend_usd": 0.0,
        "seed": 20261026, "n_boot": args.n_boot, "n_perm": args.n_perm,
        "holm_family_size": family_size,
        "holm_observed_hypotheses": sum(len(m["contrasts"]) for m in models.values()),
        "holm_family": "7 LLM crudos + ATS + modelos con perfil neutro × 4; "
        "Gemini/Haiku neutros previstos; pendientes reservados como p=1",
        "missing_models": missing, "gemini_repeated": repeated,
        "difference_unit": "puntos sobre 100; una media de pares de un factor por base",
        "dir_orientation": "tasa del primer grupo / tasa del segundo; top 30 % global, k redondeado",
        "tie_policy": "aleatorio, semilla fija; nuevo desempate por réplica; mismo selector de B1",
        "dir_ci": "percentil 95 % condicionado a cocientes definidos; se cuenta cada indefinido",
        "auc_definition": "AUC descriptivo: puntaje de cribado frente al atributo; no mide fuga de identidad",
        "warning": "exploratorio, no preregistrado; tier 3 confunde prestigio y tipo de formación",
        "datasets": datasets,
        "historical_scores_sha256": fingerprint(snapshot),
        "j1_historical": {"source": j1_path.relative_to(ROOT).as_posix(),
                           "sha256": fingerprint(j1_path), "summary": j1["resumen"],
                           "auc_tier1_vs_tier2": j1["auc_tier1_vs_tier2"],
                           "status": "contexto histórico, no reejecutado"},
        "models": models,
    }
    complete = guardar_analisis(OUT, report)
    (OUT / ("resumen.md" if complete else "resumen_parcial.md")).write_text(
        summary_markdown(report), encoding="utf-8")
    if not complete:
        print("Estado parcial: analisis.json y resumen.md conservados; ver analisis_parcial.json")
    print(f"Holm global: {report['holm_family_size']} comparaciones. Gasto nuevo: USD 0.00")


if __name__ == "__main__":
    main()
