"""El juez consume los mismos criterios y anclas que el instrumento del panel."""

import json

from nomos.agents import judge
from nomos.config import EXERCISES_DIR
from nomos.orchestrator.demo import FakeLLM

RUBRIC = json.loads(
    (EXERCISES_DIR.parent / "rubrics/rubricas_v1.json").read_text(encoding="utf-8")
)["senales"]


def test_calidad_usa_las_anclas_de_la_rubrica():
    llm = FakeLLM()
    levels = judge.score_quality_llm("pass", llm=llm, model="falso", session_id="s")
    expected = {c["id"]: c["anclas"] for c in RUBRIC["S1"]["criterios"]}
    assert set(levels) == set(expected)
    assert json.loads(llm.calls[0]["messages"][-1]["content"])["anclas"] == expected


def test_s2_pide_los_cuatro_criterios_y_sus_anclas():
    llm = FakeLLM()
    detalle = judge.score_s2_detalle([], llm=llm, model="falso", session_id="s", use_ner=False)
    assert set(detalle["criterios"]) == {"direccion", "deteccion", "correccion", "dependencia"}
    system = llm.calls[0]["messages"][0]["content"]
    for c in RUBRIC["S2"]["criterios"]:
        assert c["descripcion"] in system
        assert all(text in system for text in c["anclas"].values())


def test_s3_conserva_los_tres_criterios_y_especializa_la_pregunta():
    llm = FakeLLM()
    transcript = [
        {"speaker": "interviewer", "text": "¿Por qué?", "question_node_id": "Q-001"},
        {"speaker": "candidate", "text": "Decimal evita el truncamiento"},
    ]
    detalle = judge.score_s3_detalle(
        transcript, llm=llm, model="falso", session_id="s", use_ner=False,
    )
    anchors = json.loads(llm.calls[0]["messages"][-1]["content"])["anclas"]
    assert set(anchors) == {"correccion_conceptual", "claridad", "profundidad"}
    assert "float" in anchors["correccion_conceptual"]["0"]
    for c in RUBRIC["S3"]["criterios"]:
        if c["id"] != "correccion_conceptual":
            assert anchors[c["id"]] == c["anclas"]
    assert set(detalle["preguntas"][0]["criterios"]) == set(anchors)


def test_s3_q006_envia_el_texto_especifico_de_verificacion_al_juez():
    llm = FakeLLM()
    judge.score_s3_detalle([
        {"speaker": "interviewer", "text": "¿Qué verificaste?", "question_node_id": "Q-006"},
        {"speaker": "candidate", "text": "Comprobé un caso borde y corregí el supuesto"},
    ], llm=llm, model="falso", session_id="s", use_ner=False)
    anclas = json.loads(llm.calls[0]["messages"][-1]["content"])["anclas"]
    assert anclas["correccion_conceptual"]["0"] == (
        "Aceptó la sugerencia sin revisarla o no recuerda qué hizo"
    )
    assert "cómo lo detectó" in anclas["correccion_conceptual"]["3"]
