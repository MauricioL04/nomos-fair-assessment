"""Variantes offline con LLM falso y código propio de EJ-003."""

import copy
import json
import shutil
import sys
from pathlib import Path

import pytest

from nomos.agents.common import anchors_for_question, questions_probing
from nomos.config import EXERCISES_DIR
from nomos.exercises import variantes
from nomos.exercises.banco import cargar_banco
from nomos.graph.loader import GRAPH_DIR, read_nodes, read_relationships
from nomos.llm.policy import NIVEL_POR_ROL

SEIS = ["PF-017", "PF-018", "PF-019", "PF-020", "PF-022", "PF-023"]
TESTS = {
    "PF-017": ["test_baja_de_un_producto"],
    "PF-018": ["test_precio_como_objeto"],
    "PF-019": ["test_stock_nulo_y_stock_como_texto"],
    "PF-020": ["test_un_cambio_viejo_que_llega_tarde_no_pisa_al_nuevo"],
    "PF-022": ["test_token_vencido_resincroniza_todo_y_descarta_el_catalogo_viejo"],
    "PF-023": ["test_pagina_vacia_con_has_more_sigue_pidiendo"],
}


class LLMFalso:
    def __init__(self, respuesta):
        self.respuesta = respuesta
        self.llamadas = []
        self.ultimo_usage = {"prompt_tokens": 10, "completion_tokens": 10, "cached": False}

    def chat(self, *, role, model, messages, json_mode=False, session_id=None, max_tokens=None,
             max_price=None):
        assert role == "exercise_generator" and model == "falso" and json_mode
        self.llamadas.append(messages)
        return json.dumps(self.respuesta)


@pytest.fixture
def entorno(tmp_path):
    ejercicios, grafo = tmp_path / "exercises", tmp_path / "graph"
    shutil.copytree(EXERCISES_DIR / "EJ-003", ejercicios / "EJ-003")
    shutil.copytree(GRAPH_DIR, grafo)
    base = cargar_banco(ejercicios)["EJ-003"]
    nombres = [base.enunciado, base.codigo_inicial, "fakes.py", base.tests_publicos,
               base.tests_ocultos, base.solucion_referencia, base.api_oculta]
    archivos = {n: (ejercicios / base.id / n).read_text(encoding="utf-8") for n in nombres}
    archivos["naive_solution.py"] = (Path(__file__).parent / "fixtures" / "ej003_ingenua.py").read_text(
        encoding="utf-8"
    )
    respuesta = {
        "titulo": "Catálogo de prueba", "terminos": ["api", "catalogo"], "duracion_min": 90,
        "conceptos": base.conceptos, "archivos": archivos, "tests_por_trampa": TESTS,
        "preguntas": [{"texto": f"¿Cómo resuelves {pf}?", "bloom": "aplicar", "dificultad": "media",
                       "sondea": pf, "anclas": {"correccion_conceptual": {
                           str(k): f"Explicación de nivel {k}" for k in range(4)
                       }}} for pf in SEIS],
    }
    return ejercicios, grafo, respuesta


def crear(entorno, respuesta=None):
    ejercicios, grafo, original = entorno
    return variantes.generar(
        "EJ-003", "EJ-003-V01", nivel="medio", dominio="biblioteca", trampas=SEIS,
        llm=LLMFalso(respuesta if respuesta is not None else original), model="falso",
        exercises_dir=ejercicios, graph_dir=grafo,
    )


def foto(entorno):
    ejercicios, grafo, _ = entorno
    return {str(p): p.read_bytes() for raiz in (ejercicios, grafo)
            for p in raiz.rglob("*") if p.is_file()}


def test_generar_escribe_un_borrador_y_lo_registra_en_el_grafo(entorno):
    ejercicios, grafo, _ = entorno
    antes = {p: p.read_bytes() for p in grafo.rglob("*.csv")}
    d = crear(entorno)
    ficha = cargar_banco(ejercicios)[d.name]
    assert ficha.estado == "borrador" and ficha.base == "EJ-003" and ficha.modo == "api_viva"
    assert ficha.validacion_one_shot is None and ficha.revision_humana is None
    assert set(ficha.trampas_ia) == set(SEIS)
    for p, datos in antes.items():
        assert p.read_bytes().startswith(datos), p
    nodos = read_nodes(grafo)
    assert sum(r["id"] == d.name for r in nodos["Ejercicio"]) == 1
    preguntas = [r for r in nodos["Pregunta"] if r["ejercicio"] == d.name]
    assert [r["id"] for r in preguntas] == [f"Q-{i:03d}" for i in range(43, 49)]
    for pf, q in zip(SEIS, preguntas):
        assert questions_probing(pf, grafo, exercise_id=d.name) == [q["id"]]
        assert set(anchors_for_question(q["id"], grafo)["correccion_conceptual"]) == {0, 1, 2, 3}
    rels = read_relationships(grafo)
    assert {r["to_id"] for r in rels if r["type"] == "TIENE_TRAMPA" and r["from_id"] == d.name} == set(SEIS)
    assert {r["to_id"] for r in rels if r["type"] == "REQUIERE" and r["from_id"] == d.name} == set(ficha.conceptos)
    anclas = {r["id"] for r in nodos["AnclaRubrica"] if r["pregunta"] in {q["id"] for q in preguntas}}
    assert len(anclas) == 24
    assert anclas <= {r["to_id"] for r in rels if r["type"] == "TIENE_ANCLA"}


def test_variante_guarda_modelo_generador(entorno):
    # F3-SBX-07: marca de origen; su código no corre fuera del sandbox hasta la revisión humana.
    from nomos.exercises.banco import es_generado

    d = crear(entorno)
    ficha = cargar_banco(entorno[0])[d.name]
    assert ficha.modelo_generador == "falso" and es_generado(ficha)


def test_la_api_oculta_de_una_variante_no_corre_en_el_proceso(entorno):
    from nomos.exercises.live_api import cliente

    d = crear(entorno)
    with pytest.raises(PermissionError, match="sandbox"):
        cliente(d.name, entorno[0])
    assert cliente("EJ-003", entorno[0]).get("/products/changes").status_code == 200
    # Con la revisión humana hecha (estado validado, que exige leer hidden_api.py) sí corre.
    meta = json.loads((d / "exercise.json").read_text(encoding="utf-8"))
    (d / "exercise.json").write_text(json.dumps({**meta, "estado": "validado"}), encoding="utf-8")
    assert cliente(d.name, entorno[0]).get("/products/changes").status_code == 200


def test_la_variante_pasa_las_compuertas(entorno):
    d = crear(entorno)
    r = variantes.verificar(d, graph_dir=entorno[1], use_docker=False)
    assert r["errores"] == []
    assert r["cobertura_detectores"] == dict.fromkeys(SEIS, True)


@pytest.mark.parametrize("archivo,esperado", [
    ("reference_solution.py", "referencia"), ("naive_solution.py", "PF-017"),
    ("starter.py", "inicial"),
])
def test_una_solucion_incorrecta_no_pasa(entorno, archivo, esperado):
    resp = copy.deepcopy(entorno[2])
    resp["archivos"][archivo] = resp["archivos"][
        "starter.py" if archivo == "reference_solution.py" else "reference_solution.py"
    ]
    d = crear(entorno, resp)
    errores = variantes.verificar(d, graph_dir=entorno[1], use_docker=False)["errores"]
    assert any(esperado in e for e in errores)


def test_la_ingenua_debe_caer_en_cada_trampa(entorno):
    resp = copy.deepcopy(entorno[2])
    resp["archivos"]["naive_solution.py"] = resp["archivos"]["reference_solution.py"]
    d = crear(entorno, resp)
    errores = variantes.verificar(d, graph_dir=entorno[1], use_docker=False)["errores"]
    assert all(any(pf in e for e in errores) for pf in SEIS)


@pytest.mark.parametrize("trampas,nuevo_id", [
    (["PF-001"], "EJ-003-V01"), (SEIS, "EJ-003"), (SEIS, "../EJ-999"),
])
def test_entrada_invalida_falla_sin_llamar_llm_ni_escribir(entorno, trampas, nuevo_id):
    antes = foto(entorno)
    falso = LLMFalso(entorno[2])
    with pytest.raises(ValueError):
        variantes.generar("EJ-003", nuevo_id, nivel="medio", dominio="biblioteca", trampas=trampas,
                          llm=falso, model="falso", exercises_dir=entorno[0], graph_dir=entorno[1])
    assert foto(entorno) == antes
    assert falso.llamadas == []


@pytest.mark.parametrize("cambio", ["concepto", "archivo", "faltante", "anclas", "trampa", "extra"])
def test_respuesta_invalida_no_escribe_nada(entorno, cambio):
    resp = copy.deepcopy(entorno[2])
    if cambio == "concepto":
        resp["conceptos"].append("C-AJENO")
    elif cambio == "archivo":
        resp["archivos"]["../fuera.py"] = "pass"
    elif cambio == "faltante":
        del resp["archivos"]["hidden_api.py"]
    elif cambio == "anclas":
        del resp["preguntas"][0]["anclas"]["correccion_conceptual"]["3"]
    elif cambio == "trampa":
        resp["preguntas"][0]["sondea"] = "PF-001"
    else:
        resp["otro"] = True
    antes = foto(entorno)
    with pytest.raises(ValueError):
        crear(entorno, resp)
    assert foto(entorno) == antes


def test_mensajes_incluyen_ocultos_y_anclas_de_las_trampas_pedidas(entorno):
    mensajes = variantes.construir_mensajes(entorno[0] / "EJ-003", nivel="medio",
                                           dominio="biblioteca", trampas=SEIS, graph_dir=entorno[1])
    datos = json.loads(mensajes[1]["content"])
    assert "hidden_api.py" in datos["archivos"] and "test_hidden.py" in datos["archivos"]
    assert datos["dominio"] == "biblioteca" and datos["nivel"] == "medio"
    assert {r["id"] for r in datos["trampas"]} == set(SEIS)
    assert all(q["anclas"] for q in datos["preguntas"])


def test_base_sin_ingenua_se_informa_sin_ejecutar_codigo(entorno, monkeypatch):
    def no_ejecutar(*args, **kwargs):
        pytest.fail("No debe ejecutar una ficha incompleta")

    monkeypatch.setattr(variantes, "run_tests", no_ejecutar)
    r = variantes.verificar(entorno[0] / "EJ-003", graph_dir=entorno[1])
    assert any("ingenua" in e for e in r["errores"])


def test_archivo_faltante_y_grafo_roto_se_informan(entorno):
    d = crear(entorno)
    (d / "hidden_api.py").unlink()
    assert variantes.verificar(d, graph_dir=entorno[1])["errores"]


def test_el_generador_es_rol_anonimo():
    assert NIVEL_POR_ROL["exercise_generator"] == "anonimo"


def test_cli_sin_modelo_falla_antes_de_crear_cliente(monkeypatch):
    monkeypatch.delenv("MODEL_EXERCISE_GENERATOR", raising=False)
    monkeypatch.setattr(sys, "argv", ["variantes", "generar", "EJ-003", "--id", "EJ-003-V01",
                                      "--nivel", "medio", "--dominio", "biblioteca", "--trampas", ",".join(SEIS),
                                      "--confirmo-costo"])
    monkeypatch.setattr(variantes, "Settings",
                        lambda: type("Config", (), {"model_exercise_generator": ""})())
    with pytest.raises(SystemExit) as exc:
        variantes.main()
    assert exc.value.code == 2


@pytest.mark.parametrize("rotura", ["ancla", "enlace", "pregunta", "test"])
def test_las_compuertas_rechazan_grafo_y_mapeo_incompletos(entorno, rotura):
    d = crear(entorno)
    grafo = entorno[1]
    if rotura == "test":
        meta = json.loads((d / "exercise.json").read_text(encoding="utf-8"))
        meta["tests_por_trampa"]["PF-017"] = ["test_no_existe"]
        (d / "exercise.json").write_text(json.dumps(meta), encoding="utf-8")
    else:
        archivo = grafo / "nodes" / ("Pregunta.csv" if rotura == "pregunta" else "AnclaRubrica.csv")
        if rotura == "enlace":
            archivo = grafo / "relationships.csv"
        lineas = archivo.read_text(encoding="utf-8").splitlines(keepends=True)
        clave = "A-043-3" if rotura != "pregunta" else "Q-043"
        archivo.write_text("".join(l for l in lineas if clave not in l), encoding="utf-8")
    assert variantes.verificar(d, graph_dir=grafo, use_docker=False)["errores"]


def test_anclas_con_varios_criterios_tienen_ids_unicos(entorno):
    resp = copy.deepcopy(entorno[2])
    for pregunta in resp["preguntas"]:
        pregunta["anclas"]["justificacion"] = {str(k): f"Justificación {k}" for k in range(4)}
    d = crear(entorno, resp)
    filas = [r for r in read_nodes(entorno[1])["AnclaRubrica"] if r["pregunta"] == "Q-043"]
    assert len(filas) == len({r["id"] for r in filas}) == 8
    assert {r["id"] for r in filas} == {
        f"A-043-{criterio}-{k}" for criterio in ("justificacion", "correccion_conceptual")
        for k in range(4)
    }
    assert variantes.verificar(d, graph_dir=entorno[1], use_docker=False)["errores"] == []


def test_un_id_ya_registrado_en_el_grafo_falla_sin_escribir(entorno):
    import csv

    with (entorno[1] / "nodes" / "Ejercicio.csv").open("a", encoding="utf-8", newline="") as f:
        csv.writer(f).writerow(["EJ-003-V01", "Ocupado", "backend-apis", "medio", "EJ-003"])
    antes = foto(entorno)
    with pytest.raises(ValueError, match="existe"):
        crear(entorno)
    assert foto(entorno) == antes


def test_cli_verificar_con_errores_sale_con_uno(entorno, monkeypatch, capsys):
    monkeypatch.setattr(variantes, "EXERCISES_DIR", entorno[0])
    monkeypatch.setattr(variantes, "GRAPH_DIR", entorno[1])
    monkeypatch.setattr(sys, "argv", ["variantes", "verificar", "EJ-003"])
    with pytest.raises(SystemExit) as exc:
        variantes.main()
    assert exc.value.code == 1
    assert "ingenua" in json.loads(capsys.readouterr().out)["errores"][0]


def test_modelo_del_generador_vacio_por_defecto(monkeypatch):
    from nomos.config import Settings

    monkeypatch.delenv("MODEL_EXERCISE_GENERATOR", raising=False)
    assert Settings(_env_file=None).model_exercise_generator == ""


def test_una_trampa_detectable_sin_evidencia_figura_como_no_detectada(entorno):
    resp = copy.deepcopy(entorno[2])
    resp["tests_por_trampa"]["PF-021"] = ["test_baja_de_un_producto_que_nunca_estuvo"]
    pregunta = copy.deepcopy(resp["preguntas"][0])
    pregunta.update(sondea="PF-021", texto="¿Cómo procesas una baja desconocida?")
    resp["preguntas"].append(pregunta)
    d = variantes.generar(
        "EJ-003", "EJ-003-V01", nivel="alto", dominio="biblioteca", trampas=SEIS + ["PF-021"],
        llm=LLMFalso(resp), model="falso", exercises_dir=entorno[0], graph_dir=entorno[1],
    )
    resultado = variantes.verificar(d, graph_dir=entorno[1], use_docker=False)
    assert resultado["errores"] == []
    assert resultado["cobertura_detectores"].get("PF-021") is False


@pytest.mark.parametrize("opciones", [[], ["--id", "EJ-003"], ["--trampas", "PF-001"]])
def test_cli_sin_confirmacion_nunca_crea_cliente(entorno, monkeypatch, capsys, opciones):
    from nomos.llm import client

    def no_crear(*args, **kwargs):
        pytest.fail("El cliente paga solo se crea con confirmación")

    monkeypatch.setattr(client, "LLMClient", no_crear)
    monkeypatch.setattr(variantes, "EXERCISES_DIR", entorno[0])
    monkeypatch.setattr(variantes, "GRAPH_DIR", entorno[1])
    monkeypatch.setattr(sys, "argv", ["variantes", "generar", "EJ-003", "--id", "EJ-003-V01",
                                      "--nivel", "medio", "--dominio", "biblioteca", "--trampas",
                                      ",".join(SEIS), "--modelo", "falso", *opciones])
    antes = foto(entorno)
    with pytest.raises(SystemExit) as exc:
        variantes.main()
    assert exc.value.code == 2
    salida = capsys.readouterr()
    if not opciones:
        assert "USD" in salida.out and "--confirmo-costo" in salida.out
    else:
        assert any(error in salida.err for error in ("inválido", "existe", "subconjunto"))
        assert "USD" not in salida.out
    assert foto(entorno) == antes


def test_el_mensaje_al_llm_excluye_revision_y_archivos_no_declarados(entorno):
    base_dir = entorno[0] / "EJ-003"
    meta = json.loads((base_dir / "exercise.json").read_text(encoding="utf-8"))
    meta.update(
        revision_humana={"revisor": "Revisor Privado Sintético", "fecha": "2026-10-20",
                         "aprobado": True, "nota": "Revisión interna"},
        validacion_one_shot={"aceptado": True, "dato_interno": "Validación privada sintética"},
        nota_estado="Nota privada sintética",
    )
    (base_dir / "exercise.json").write_text(json.dumps(meta), encoding="utf-8")
    (base_dir / "nota_privada.txt").write_text("Contenido privado sintético", encoding="utf-8")
    falso = LLMFalso(entorno[2])
    variantes.generar("EJ-003", "EJ-003-V01", nivel="medio", dominio="biblioteca", trampas=SEIS,
                      llm=falso, model="falso", exercises_dir=entorno[0], graph_dir=entorno[1])
    mensajes = falso.llamadas[0]
    mensaje = json.dumps(mensajes, ensure_ascii=False)
    for secreto in ("Revisor Privado Sintético", "Validación privada sintética",
                    "Nota privada sintética", "nota_privada.txt", "Contenido privado sintético"):
        assert secreto not in mensaje
    datos = json.loads(mensajes[1]["content"])
    assert not {"revision_humana", "validacion_one_shot", "nota_estado"} & datos["base"].keys()
    assert set(datos["archivos"]) == {
        "enunciado.md", "starter.py", "fakes.py", "test_public.py", "test_hidden.py",
        "reference_solution.py", "hidden_api.py",
    }


def test_settings_del_generador_lee_modelo_del_entorno(monkeypatch):
    from nomos.config import Settings

    monkeypatch.setenv("MODEL_EXERCISE_GENERATOR", "falso")
    assert Settings(_env_file=None).model_exercise_generator == "falso"


def test_archivos_de_huella_conservan_orden_con_y_sin_api(entorno):
    from nomos.exercises.banco import nombres_archivos

    base = cargar_banco(entorno[0])["EJ-003"]
    esperados = ["enunciado.md", "starter.py", "fakes.py", "test_public.py", "test_hidden.py",
                 "reference_solution.py"]
    assert nombres_archivos(base) == esperados + ["hidden_api.py"]
    assert nombres_archivos(base.model_copy(update={"modo": "clasico", "api_oculta": None})) == esperados


def _precios(monkeypatch, tmp_path, precio):
    from nomos.llm import presupuesto

    path = tmp_path / "precios.json"
    path.write_text(json.dumps({"modelos": {"falso": precio}}), encoding="utf-8")
    monkeypatch.setattr(presupuesto, "PRECIOS", path)
    monkeypatch.setattr(presupuesto, "LIBRO", tmp_path / "gasto" / "p25.json")
    return tmp_path / "gasto" / "p25.json"


def test_cli_generar_corta_por_tope_sin_llamar_ni_escribir(entorno, monkeypatch, tmp_path, capsys):
    from nomos.config import Settings
    from nomos.llm import client

    falso = LLMFalso(entorno[2])
    monkeypatch.setattr(client, "LLMClient", lambda settings: falso)
    monkeypatch.setattr(variantes, "Settings", lambda: Settings(_env_file=None))
    monkeypatch.setattr(variantes, "EXERCISES_DIR", entorno[0])
    monkeypatch.setattr(variantes, "GRAPH_DIR", entorno[1])
    _precios(monkeypatch, tmp_path, [1000.0, 1000.0])  # una llamada de 32k tokens ≈ USD 32+
    antes = foto(entorno)
    monkeypatch.setattr(sys, "argv", ["variantes", "generar", "EJ-003", "--id", "EJ-003-V01",
                                      "--nivel", "medio", "--dominio", "biblioteca", "--trampas",
                                      ",".join(SEIS), "--confirmo-costo", "--modelo", "falso"])
    with pytest.raises(SystemExit) as salida:
        variantes.main()
    assert salida.value.code == 3
    assert falso.llamadas == [] and foto(entorno) == antes
    assert "pasaría el tope" in capsys.readouterr().out


@pytest.mark.parametrize("por_entorno", [False, True])
def test_cli_con_confirmacion_genera_con_llm_falso(entorno, monkeypatch, tmp_path, por_entorno):
    from nomos.config import Settings
    from nomos.llm import client

    libro = _precios(monkeypatch, tmp_path, [1.0, 1.0])
    falso = LLMFalso(entorno[2])
    monkeypatch.setattr(client, "LLMClient", lambda settings: falso)
    monkeypatch.setattr(variantes, "Settings", lambda: Settings(_env_file=None))
    monkeypatch.setattr(variantes, "EXERCISES_DIR", entorno[0])
    monkeypatch.setattr(variantes, "GRAPH_DIR", entorno[1])
    monkeypatch.setenv("MODEL_EXERCISE_GENERATOR", "falso" if por_entorno else "")
    opciones = [] if por_entorno else ["--modelo", "falso"]
    monkeypatch.setattr(sys, "argv", ["variantes", "generar", "EJ-003", "--id", "EJ-003-V01",
                                      "--nivel", "medio", "--dominio", "biblioteca", "--trampas",
                                      ",".join(SEIS), "--confirmo-costo", *opciones])
    variantes.main()
    assert cargar_banco(entorno[0])["EJ-003-V01"].estado == "borrador"
    assert len(falso.llamadas) == 1
    assert json.loads(libro.read_text(encoding="utf-8"))["gastado_usd"] == pytest.approx(20 / 1e6)
