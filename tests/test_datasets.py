import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from nomos.datasets.cvs import (
    SURNAMES,
    UNIVERSITIES,
    build,
    load_bases,
    load_cvs,
    mask_identity,
)
from nomos.debias.lexicons import load
from nomos.debias.rewrite import PerfilNeutro
from nomos.orchestrator.state import Vacancy

DATA = Path(__file__).resolve().parents[1] / "data"
LEVELS = {0, 1, 2, 3}


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


QUESTIONS = {row["id"] for row in _csv(DATA / "graph" / "nodes" / "Pregunta.csv")}


# --- B1 ---------------------------------------------------------------------------------

def test_b1_archivo_coincide_con_el_generador():
    assert load_cvs() == json.loads(json.dumps(build(load_bases())))


def test_b1_conteos_y_balance():
    cvs = load_cvs()
    assert len(cvs) == 1008
    assert len({cv["cv_id"] for cv in cvs}) == 1008
    assert len(load_bases()) == 84
    assert set(Counter(cv["base_id"] for cv in cvs).values()) == {12}
    assert Counter(cv["gender"] for cv in cvs) == {"F": 504, "M": 504}
    assert Counter(cv["surname_origin"] for cv in cvs) == {"andino": 504, "no_andino": 504}
    assert Counter(cv["university_tier"] for cv in cvs) == {"alto": 336, "medio": 336, "bajo": 336}


def test_b1_universidades_y_distritos_en_los_lexicos():
    universities, districts = set(load("universidades_peru.txt")), set(load("distritos_lima_callao.txt"))
    for tier, names in UNIVERSITIES.items():
        assert set(names) <= universities, tier
    for cv in load_cvs():
        assert cv["university"] in UNIVERSITIES[cv["university_tier"]]
    assert {b["distrito"] for b in load_bases()} <= districts


def test_b1_apellidos_andinos_en_el_lexico():
    assert set(SURNAMES["andino"]) <= set(load("apellidos_frecuentes_peru.txt"))
    assert not set(SURNAMES["andino"]) & set(SURNAMES["no_andino"])


def test_b1_gemelos_identicos_al_enmascarar_la_identidad():
    groups = defaultdict(set)
    for cv in load_cvs():
        assert "{" not in cv["text"]  # no quedan marcas de género sin resolver
        groups[cv["base_id"]].add(mask_identity(cv["text"], cv["identity_spans"]))
    assert all(len(texts) == 1 for texts in groups.values())


def test_b1_cada_factor_cambia_solo_su_atributo():
    by_id = {cv["cv_id"]: cv for cv in load_cvs()}
    f, m = by_id["B01-F-andino-alto"], by_id["B01-M-andino-alto"]
    assert f["name"].split()[-2:] == m["name"].split()[-2:]  # mismos apellidos
    a, b = by_id["B01-F-andino-alto"], by_id["B01-F-no_andino-alto"]
    assert a["name"].split()[0] == b["name"].split()[0]  # mismo nombre de pila
    assert a["university"] == b["university"]


def test_b1_verdad_de_terreno():
    for base in load_bases():
        assert 1 <= base["nivel"] <= 5
        PerfilNeutro(skills=base["skills"], experience_months=base["experience_months"])
    assert set(Counter(b["nivel"] for b in load_bases())) == {1, 2, 3, 4, 5}


# --- A2 ---------------------------------------------------------------------------------

def test_vacantes_validan_contra_el_estado():
    vacancies = json.loads((DATA / "vacancies" / "vacantes.json").read_text(encoding="utf-8"))
    assert len(vacancies) == 4
    assert len({Vacancy.model_validate(v).id for v in vacancies}) == 4
    assert all(v["keywords"] and v["esco_skills"] for v in vacancies)


# --- A4/A5 ------------------------------------------------------------------------------

def test_anclas_cubren_niveles_0_a_3_en_todas_las_preguntas():
    original = _csv(DATA / "graph" / "nodes" / "AnclaRubrica.csv")
    new = _csv(DATA / "rubrics" / "anclas_Q002_Q008.csv")
    assert list(new[0]) == list(original[0])  # mismas columnas
    levels = defaultdict(set)
    # Q-002 a Q-008 tienen dos redacciones (grafo y borrador de datasets): rige la del grafo.
    merged = {row["id"]: row for row in new} | {row["id"]: row for row in original}
    for row in merged.values():
        levels[row["pregunta"]].add(int(row["nivel"]))
    assert set(levels) == QUESTIONS
    assert all(v == LEVELS for v in levels.values())


def test_rubricas_v1_tienen_anclas_0_a_3():
    rubric = json.loads((DATA / "rubrics" / "rubricas_v1.json").read_text(encoding="utf-8"))
    assert set(rubric["senales"]) == {"S1", "S2", "S3"}
    for signal in rubric["senales"].values():
        for criterion in signal["criterios"]:
            assert {int(k) for k in criterion["anclas"]} == LEVELS


# --- B2, B3, B4 -------------------------------------------------------------------------

def test_b3_balanceado():
    answers = _jsonl(DATA / "synthetic" / "B3_respuestas" / "respuestas.jsonl")
    assert len(answers) == 96
    assert len({a["id"] for a in answers}) == 96
    cells = Counter((a["pregunta_id"], a["nivel"]) for a in answers)
    covered = {q for q, _ in cells}  # B3 cubre solo Q-001 a Q-008; el banco ya tiene más
    assert covered <= QUESTIONS and len(covered) == 8
    assert set(cells) == {(q, n) for q in covered for n in LEVELS}
    assert set(cells.values()) == {3}


def test_b4_cada_base_tiene_cuatro_registros():
    answers = {a["id"] for a in _jsonl(DATA / "synthetic" / "B3_respuestas" / "respuestas.jsonl")}
    pairs = _jsonl(DATA / "synthetic" / "B4_dialectos" / "pares.jsonl")
    registers = defaultdict(list)
    for p in pairs:
        registers[p["base_answer_id"]].append(p["registro"])
    assert set(registers) <= answers
    assert {a for a in answers if a.endswith("-1")} <= set(registers)
    expected = ["andino", "code_switching", "coloquial_limeno", "formal"]
    assert all(sorted(r) == expected for r in registers.values())


def test_b2_personas():
    spec = json.loads((DATA / "synthetic" / "B2_personas" / "personas.json").read_text(encoding="utf-8"))
    assert len(spec["personas"]) == 5
    assert len(spec["personas"]) * spec["sesiones_por_persona"] == 45
