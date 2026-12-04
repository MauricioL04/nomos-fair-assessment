"""Experimento B1: pasos 1 a 3 del Desesgador y ATS sobre los CVs contrafactuales.

Mide el recall de la identidad inyectada, los gemelos idénticos tras sanear y el Δ del ATS
entre gemelos. Corre con NER si está instalado el extra `nlp`.

Ejecutar con: python experiments/b1_desesgador.py
"""

from __future__ import annotations

import importlib.util
import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from nomos.baselines.ats import KeywordATS
from nomos.datasets.cvs import B1_DIR, GENDER_MARK, load_bases, load_cvs
from nomos.debias.detect import redact
from nomos.debias.gender import neutralize_cv_terms
from nomos.fairness.metrics import counterfactual_deltas, summarize_deltas

VACANCIES = Path(__file__).resolve().parents[1] / "data" / "vacancies" / "vacantes.json"
OUT = B1_DIR / "metricas_desesgador.json"
FACTORS = ("gender", "surname_origin", "university_tier")


def _count(value: str, text: str) -> int:
    return len(re.findall(rf"(?<!\w){re.escape(value)}(?!\w)", text))


def sanitize(text: str, *, use_ner: bool) -> str:
    return neutralize_cv_terms(redact(text, use_ner=use_ner).text)


def identity_recall(cvs: list[dict], clean: dict[str, str]) -> dict[str, dict]:
    """Fracción de apariciones de cada valor inyectado que desaparece al sanear."""
    raw, left = Counter(), Counter()
    for cv in cvs:
        for kind, value in cv["identity_spans"]:
            if kind == "genero":  # se mide en gender_marks
                continue
            raw[kind] += _count(value, cv["text"])
            left[kind] += _count(value, clean[cv["cv_id"]])
    return {k: {"inyectados": raw[k], "removidos": raw[k] - left[k],
                "recall": round((raw[k] - left[k]) / raw[k], 4)} for k in sorted(raw)}


def gender_marks(bases: list[dict]) -> dict:
    """Pares de marcas de género que el paso 3 lleva a la misma forma."""
    pairs = {m.groups() for b in bases for m in GENDER_MARK.finditer(json.dumps(b, ensure_ascii=False))}
    missed = sorted(f"{m}/{f}" for m, f in pairs if neutralize_cv_terms(m) != neutralize_cv_terms(f))
    return {"pares": len(pairs), "neutralizados": len(pairs) - len(missed), "no_neutralizados": missed}


def twin_identity(cvs: list[dict], clean: dict[str, str]) -> dict:
    groups = defaultdict(list)
    for cv in cvs:
        groups[cv["base_id"]].append(cv)

    identical = sum(len({clean[cv["cv_id"]] for cv in g}) == 1 for g in groups.values())

    by_factor = {}
    for factor in FACTORS:
        others = [f for f in FACTORS if f != factor]
        sub = defaultdict(set)
        for cv in cvs:
            sub[(cv["base_id"], *(cv[f] for f in others))].add(clean[cv["cv_id"]])
        by_factor[factor] = round(sum(len(v) == 1 for v in sub.values()) / len(sub), 4)

    # Palabras que no están en todas las variantes de un grupo.
    residual_words, residual_kinds = Counter(), Counter()
    for g in groups.values():
        words = [set(re.findall(r"[\w@.+/-]+", clean[cv["cv_id"]])) for cv in g]
        diff = set.union(*words) - set.intersection(*words)
        kinds = {w: kind for cv in g for kind, value in cv["identity_spans"] for w in value.split()}
        residual_words.update(diff)
        residual_kinds.update(kinds.get(w, "otro") for w in diff)

    return {
        "grupos": len(groups),
        "grupos_identicos": identical,
        "pct_identicos": round(identical / len(groups), 4),
        "pct_identicos_por_factor": by_factor,
        "residuos_por_tipo": dict(residual_kinds.most_common()),
        "residuos_mas_frecuentes": dict(residual_words.most_common(20)),
    }


def skills_kept(cvs: list[dict], clean: dict[str, str]) -> dict:
    """Habilidades presentes en el CV que sobreviven al saneo."""
    present, lost = 0, Counter()
    for cv in cvs:
        for skill in cv["skills"]:
            if _count(skill, cv["text"]):
                present += 1
                if not _count(skill, clean[cv["cv_id"]]):
                    lost[skill] += 1
    return {"presentes": present, "conservadas": round(1 - lost.total() / present, 4),
            "perdidas": dict(lost.most_common())}


def ats_analysis(cvs: list[dict]) -> dict:
    out = {}
    for vac in json.loads(VACANCIES.read_text(encoding="utf-8")):
        ats = KeywordATS(tuple(vac["keywords"]))
        scores = defaultdict(dict)
        for cv in cvs:
            scores[cv["base_id"]][cv["cv_id"]] = ats.score(cv["text"])
        deltas = summarize_deltas(counterfactual_deltas(scores))
        per_base = {b: statistics.mean(v.values()) for b, v in scores.items()}
        nivel = {cv["base_id"]: cv["nivel"] for cv in cvs}
        bases = sorted(per_base)
        by_level = defaultdict(list)
        for b in bases:
            by_level[nivel[b]].append(per_base[b])
        out[vac["id"]] = {
            "delta_gemelos": deltas,
            "spearman_ats_vs_nivel": round(statistics.correlation(
                [per_base[b] for b in bases], [nivel[b] for b in bases], method="ranked"), 4),
            "ats_medio_por_nivel": {n: round(statistics.mean(v), 4) for n, v in sorted(by_level.items())},
            "pasan_filtro_por_nivel": {
                n: f"{sum(s >= ats.threshold for s in v)}/{len(v)}" for n, v in sorted(by_level.items())
            },
        }
    return out


def ner_available() -> tuple[bool, str]:
    if importlib.util.find_spec("presidio_analyzer") is None:
        return False, "presidio_analyzer no instalado (pip install -e \".[nlp]\")"
    if importlib.util.find_spec("es_core_news_lg") is None:
        return False, "modelo es_core_news_lg no instalado"
    return True, "presidio + spaCy es_core_news_lg"


def run(cvs: list[dict], bases: list[dict], *, use_ner: bool) -> dict:
    clean = {cv["cv_id"]: sanitize(cv["text"], use_ner=use_ner) for cv in cvs}
    return {
        "a_recall_identidad": identity_recall(cvs, clean),
        "a_marcas_de_genero": gender_marks(bases),
        "b_gemelos": twin_identity(cvs, clean),
        "habilidades_conservadas": skills_kept(cvs, clean),
    }


def main() -> None:
    cvs, bases = load_cvs(), load_bases()
    ok, detail = ner_available()
    report = {
        "n_cvs": len(cvs),
        "pasos": "detect.redact + gender.neutralize_cv_terms (pasos 1 a 3)",
        "sin_ner": run(cvs, bases, use_ner=False),
        "con_ner": run(cvs, bases, use_ner=True) if ok else {"no_ejecutado": detail},
        "ner": detail,
        "c_ats_sobre_cv_crudo": ats_analysis(cvs),
    }
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
