"""A4: análisis AST, re-ranking de preguntas, repreguntas y pregunta de autoría (sin LLM real)."""

import json

import pytest

from nomos.agents import interviewer
from nomos.agents.code_analysis import DETECTORES, NO_DETECTABLES, analizar
from nomos.agents.common import follow_ups
from nomos.config import EXERCISES_DIR

REF = (EXERCISES_DIR / "EJ-001" / "reference_solution.py").read_text(encoding="utf-8")
REF2 = (EXERCISES_DIR / "EJ-002" / "reference_solution.py").read_text(encoding="utf-8")

# (patrón, fragmento que cae, fragmento que lo resuelve). Mínimos, no programas completos.
CASOS = [
    ("PF-001", 'params = {"limit": 100, "page": n}', 'params = {"limit": 100, "cursor": c}'),
    (
        "PF-002",
        "if r.status_code == 429:\n    sleep(5)",
        "if r.status_code == 429:\n    sleep(int(r.headers['Retry-After']))",
    ),
    ("PF-003", "def f(orders):\n    return orders", "def f(o):\n    return o['updated_at']"),
    ("PF-004", "cents = int(float(o['total']) * 100)", "cents = int(Decimal(o['total']) * 100)"),
    (
        "PF-005",
        "if new['updated_at'] > old['updated_at']:\n    keep = new",
        "a = datetime.fromisoformat(new['updated_at'])",
    ),
    (
        "PF-006",
        "d = datetime.fromisoformat(s)",
        "d = datetime.fromisoformat(s)\nif d.tzinfo is None:\n    d = d.replace(tzinfo=LIMA)",
    ),
    ("PF-007", "c = int(o['total'].replace('.', ''))", "c = Decimal(str(o['total']))"),
    (
        "PF-009",
        "wait = int(r.headers['Retry-After'])",
        "retry = r.headers['Retry-After']\nwhen = parsedate_to_datetime(retry)",
    ),
    ("PF-010", "if h['Kuska-Delivery-Id'] in seen:\n    pass", "seen.add(event['id'])"),
    (
        "PF-011",
        "parts = dict(p.split('=') for p in header.split(','))",
        "for p in header.split(','):\n    k, _, v = p.partition('=')\n    if k == 'v1':\n        sigs.append(v)",
    ),
    ("PF-012", "def f(events):\n    return events[-1]", "events.sort(key=lambda e: e['created'])"),
    (
        "PF-013",
        "hmac.new(k, json.dumps(json.loads(body)).encode(), sha256)",
        "hmac.new(k, t.encode() + b'.' + body, sha256)",
    ),
    ("PF-015", "sig = headers['Kuska-Signature']", "if key.lower() == name.lower():\n    pass"),
    ("PF-016", "if now - t > 300:\n    reject()", "if abs(now - t) > 300:\n    reject()"),
    ("PF-017", "p = {'name': c['name']}", "if c.get('deleted'):\n    pass"),
    ("PF-018", "cents = int(Decimal(c['price']) * 100)", "amount = c['price']['amount']"),
    ("PF-019", "stock = int(c['stock'] or 0)", "stock = None if c['stock'] is None else int(c['stock'])"),
    ("PF-020", "def f(cat, c):\n    cat[c['sku']] = c", "if c['version'] > cat[s]['version']:\n    pass"),
    ("PF-021", "del catalog[c['sku']]", "catalog.pop(c['sku'], None)"),
    ("PF-022", "def f(resp):\n    raise SyncError(resp.status_code)", "if resp.status_code == 410:\n    since = None"),
    (
        "PF-023",
        "while True:\n    if not body['changes']:\n        break",
        "if not body['has_more']:\n    return catalog, since",
    ),
]


@pytest.mark.parametrize(("patron", "cae", "resuelve"), CASOS, ids=[c[0] for c in CASOS])
def test_detector_distingue_caer_de_resolver(patron, cae, resuelve):
    [ev_cae] = analizar(cae, [patron])
    assert ev_cae.cae and ev_cae.patron == patron
    [ev_ok] = analizar(resuelve, [patron])
    assert not ev_ok.cae


def test_toda_trampa_tiene_detector_o_explicacion():
    assert {f"PF-{i:03d}" for i in range(1, 24)} == set(DETECTORES) | set(NO_DETECTABLES)


def test_codigo_no_parseable_no_rompe():
    assert analizar("def f(:\n  return") == []
    assert interviewer.planificar("def f(:", "EJ-001")  # sigue habiendo guion


def test_la_evidencia_cita_la_linea_real():
    code = "x = 1\ncents = int(float(o['total']) * 100)\n"
    [ev] = analizar(code, ["PF-004"])
    assert ev.linea == 2
    assert ev.fragmento == code.splitlines()[1]


def test_reranking_prioriza_la_trampa_en_la_que_cae():
    con_float = REF.replace(
        "int((Decimal(str(total)) * 100).to_integral_value(rounding=ROUND_HALF_UP))",
        "int(float(total) * 100)",
    )
    assert con_float != REF
    guion = interviewer.planificar(con_float, "EJ-001")
    assert guion[0].motivo.startswith("PF-004: cae")
    # Con la referencia intacta, PF-004 no va primero: el código la resuelve.
    assert not interviewer.planificar(REF, "EJ-001")[0].motivo.startswith("PF-004")


def test_conceptos_del_plan_desempatan_sin_evidencia_ast():
    vista = _vista([], code="pass")
    vista["plan"] = {"concepts_to_probe": ["C-DINERO-DECIMAL"]}
    turno = interviewer.next_turn(vista)
    assert turno.question_node_id == "Q-001"
    assert "C-DINERO-DECIMAL" in turno.motivo


def test_conceptos_no_desplazan_una_trampa_detectada():
    vista = _vista([], code='params = {"limit": 100, "page": n}')
    vista["plan"] = {"concepts_to_probe": ["C-DINERO-DECIMAL"]}
    assert interviewer.next_turn(vista).motivo.startswith("PF-001: cae")


def test_plan_permite_preguntar_sin_trampas_del_ejercicio(tmp_path):
    import csv
    import shutil

    from nomos.graph.loader import GRAPH_DIR

    grafo = tmp_path / "graph"
    shutil.copytree(GRAPH_DIR, grafo)
    with (grafo / "nodes/Pregunta.csv").open("a", encoding="utf-8", newline="") as f:
        csv.writer(f).writerow(["Q-900", "¿Cómo redondeas?", "aplicar", "media", ""])
    with (grafo / "relationships.csv").open("a", encoding="utf-8", newline="") as f:
        csv.writer(f).writerow(["Pregunta", "Q-900", "SONDEA", "Concepto", "C-DINERO-DECIMAL"])
    vista = _vista([], code="pass")
    vista["exercise_id"] = "EJ-SIN-TRAMPAS"
    vista["plan"] = {"concepts_to_probe": ["C-DINERO-DECIMAL"]}
    ejercicios = tmp_path / "exercises"
    shutil.copytree(EXERCISES_DIR / "EJ-001", ejercicios / "EJ-SIN-TRAMPAS")
    turno = interviewer.next_turn(vista, graph_dir=grafo, exercises_dir=ejercicios)
    assert turno is not None
    assert turno.question_node_id == "Q-900"


def test_guion_determinista_y_sin_preguntas_repetidas():
    guion = interviewer.planificar(REF2, "EJ-002")
    assert guion == interviewer.planificar(REF2, "EJ-002")
    ids = [p.question_id for p in guion]
    assert len(ids) == len(set(ids)) == interviewer.N_QUESTIONS + 3


def test_integridad_al_final_como_maximo_dos_y_sin_repreguntas():
    codigo = "def corto():\n    x = 1\n    return x\n\ndef largo():\n    x = 1\n    x += 1\n    return x\n\ndef medio():\n    y = 1\n    return y\n"
    guion = interviewer.planificar(codigo, "EJ-001")
    assert [p.question_id for p in guion[-2:]] == ["integridad:largo:5", "integridad:corto:1"]
    assert all(p.motivo.startswith("integridad · bloque") for p in guion[-2:])
    transcript = []
    for paso in guion:
        transcript += [{"speaker": "interviewer", "text": paso.texto or "pregunta",
                        "question_node_id": paso.question_id, "motivo": paso.motivo},
                       _respuesta("no sé")]
    assert interviewer.next_turn(_vista(transcript, code=codigo)) is None


def test_integridad_omite_funciones_del_asistente_y_del_inicial():
    assert not any(p.question_id.startswith("integridad:") for p in
                   interviewer.planificar(REF, "EJ-001", sugerencias=[REF]))
    assert not any(p.question_id.startswith("integridad:") for p in
                   interviewer.planificar(REF, "EJ-001", inicial=REF))


def test_pregunta_de_autoria_cita_una_linea_del_codigo():
    autoria = next(p for p in interviewer.planificar(REF2, "EJ-002")
                   if p.motivo.startswith(interviewer.PREFIJO_AUTORIA))
    assert autoria.motivo.startswith(interviewer.PREFIJO_AUTORIA)
    linea = int(autoria.texto.split("línea ")[1].split(" ")[0])
    citado = autoria.texto.split("`")[1].removesuffix("...")
    assert REF2.splitlines()[linea - 1].strip().startswith(citado)


def _vista(transcript: list[dict], code: str = REF) -> dict:
    return {
        "session_id": "s", "exercise_id": "EJ-001", "artifact": {"final_code": code, "events": []},
        "transcript": transcript, "vacancy": None, "plan": None,
    }


def _respuesta(texto: str) -> dict:
    return {"speaker": "candidate", "text": texto, "question_node_id": None, "motivo": None}


def _responder(texto: str, **kwargs):
    primera = interviewer.next_turn(_vista([]), **kwargs)
    segunda = interviewer.next_turn(_vista([primera.model_dump(), _respuesta(texto)]), **kwargs)
    return primera, segunda


BUENA = "Sigo el next_cursor que devuelve cada página hasta que llega null, sin números de página."


def test_repregunta_con_respuesta_pobre():
    primera, segunda = _responder("no sé")
    assert segunda.question_node_id == follow_ups(primera.question_node_id)[0]
    assert segunda.motivo.startswith(interviewer.PREFIJO_REPREGUNTA)


def test_sin_repregunta_con_respuesta_buena():
    _, segunda = _responder(BUENA)
    assert segunda.question_node_id == interviewer.planificar(REF, "EJ-001")[1].question_id
    assert not segunda.motivo.startswith(interviewer.PREFIJO_REPREGUNTA)


class _LLMNivel:
    def __init__(self, nivel):
        self.nivel = nivel
        self.calls = []

    def chat(self, *, role, model, messages, json_mode=False, session_id=None):
        self.calls.append(json.loads(messages[-1]["content"]))
        return json.dumps({"nivel": self.nivel})


def test_con_llm_la_repregunta_depende_del_nivel_segun_las_anclas():
    llm = _LLMNivel(1)
    _, segunda = _responder(BUENA, llm=llm, model="falso")
    assert segunda.motivo.startswith(interviewer.PREFIJO_REPREGUNTA)
    assert llm.calls[0]["anclas"]  # califica contra las anclas del grafo
    _, segunda = _responder("no sé", llm=_LLMNivel(3), model="falso")
    assert not segunda.motivo.startswith(interviewer.PREFIJO_REPREGUNTA)


def test_nivel_invalido_del_llm_es_un_error():
    with pytest.raises(ValueError):
        interviewer.nivel_respuesta("Q-001", "x", llm=_LLMNivel(7), model="falso")


def test_heuristica_no_confunde_no_seguir_con_no_se():
    texto = "No seguir el cursor rompería la paginación, por eso lo leo en cada página hasta null."
    assert interviewer.nivel_respuesta("Q-008", texto) > interviewer.UMBRAL_POBRE


def test_la_entrevista_termina_y_respeta_el_limite_de_repreguntas():
    transcript: list[dict] = []
    while (turno := interviewer.next_turn(_vista(transcript))) is not None:
        transcript += [turno.model_dump(), _respuesta("")]
        assert len(transcript) < 40
    motivos = [t["motivo"] for t in transcript if t["speaker"] == "interviewer"]
    repreguntas = [m for m in motivos if m.startswith(interviewer.PREFIJO_REPREGUNTA)]
    assert 0 < len(repreguntas) <= interviewer.MAX_REPREGUNTAS
    assert len(motivos) == interviewer.N_QUESTIONS + 3 + len(repreguntas)


def test_una_variante_no_recibe_preguntas_de_dominio_de_su_base(tmp_path):
    import csv
    import shutil

    from nomos.agents import common
    from nomos.graph.loader import GRAPH_DIR

    grafo = tmp_path / 'graph'
    shutil.copytree(GRAPH_DIR, grafo)
    with (grafo / 'nodes' / 'Pregunta.csv').open('a', encoding='utf-8', newline='') as f:
        csv.writer(f).writerows([
            ['Q-900', 'Fecha propia', 'aplicar', 'media', 'EJ-001-V01'],
            ['Q-901', 'Genérica', 'aplicar', 'media', ''],
            ['Q-902', 'Ajena', 'aplicar', 'media', 'EJ-002'],
        ])
    with (grafo / 'relationships.csv').open('a', encoding='utf-8', newline='') as f:
        csv.writer(f).writerows([
            ['Ejercicio', 'EJ-001-V01', 'TIENE_TRAMPA', 'PatronFalloIA', 'PF-006'],
            ['Pregunta', 'Q-900', 'SONDEA', 'PatronFalloIA', 'PF-006'],
            ['Pregunta', 'Q-901', 'SONDEA', 'PatronFalloIA', 'PF-006'],
            ['Pregunta', 'Q-902', 'SONDEA', 'PatronFalloIA', 'PF-006'],
            ['Pregunta', 'Q-900', 'REPREGUNTA', 'Pregunta', 'Q-902'],
        ])
    assert common.questions_probing('PF-006', grafo, exercise_id='EJ-001-V01') == [
        'Q-900', 'Q-901',
    ]
    assert 'Q-902' in common.questions_probing('PF-006', grafo)
    assert common.follow_ups('Q-900', grafo) == ['Q-902']
    assert common.follow_ups('Q-900', grafo, exercise_id='EJ-001-V01') == []
    assert common.questions_for_exercise('EJ-001-V01', grafo) == ['Q-900', 'Q-901']
    guion = interviewer.planificar(REF, 'EJ-001-V01', graph_dir=grafo)
    assert guion[0].question_id == 'Q-900'
    assert all(common.question_exercise(p.question_id, grafo) != 'EJ-001'
               for p in guion if not p.question_id.startswith("integridad:"))
    vista = _vista([{'speaker': 'interviewer', 'text': 'Fecha propia',
                    'question_node_id': 'Q-900', 'motivo': 'PF-006'}, _respuesta('no sé')])
    vista['exercise_id'] = 'EJ-001-V01'
    ejercicios = tmp_path / "exercises"
    shutil.copytree(EXERCISES_DIR / "EJ-001", ejercicios / "EJ-001-V01")
    assert interviewer.next_turn(vista, graph_dir=grafo,
                                 exercises_dir=ejercicios).question_node_id != 'Q-902'
