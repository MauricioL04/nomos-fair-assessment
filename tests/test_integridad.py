"""Política de integridad: determinista, mínima y separada del puntaje."""

from datetime import UTC, datetime

import pytest

from nomos.orchestrator.demo import FakeLLM
from nomos.orchestrator.live import LiveSession
from nomos.orchestrator.state import SessionState

AHORA = datetime(2026, 10, 27, tzinfo=UTC)


def _vista(eventos=(), sugerencias=(), codigo="", transcript=()):
    return {"session_id": "s", "exercise_id": "EJ-001",
            "artifact": {"final_code": codigo, "events": [
                {"kind": "suggestion", "payload": {"text": s}} for s in sugerencias]},
            "transcript": list(transcript),
            "integridad": {"eventos": list(eventos), "truncado": False}}


def _evento(tipo, t=0, **datos):
    return {"ts": AHORA, "t_cliente": t, "tipo": tipo, "datos": datos}


def _reglas(eventos, **kw):
    from nomos.integridad import informe
    return {a["regla"] for a in informe(_vista(eventos), **kw)["alertas"]}


def test_estado_sin_integridad_se_restaura_vacio():
    s = SessionState.model_validate({"session_id": "viejo"})
    assert s.integridad.eventos == [] and s.integridad.truncado is False


def test_integridad_sobrevive_snapshot_restore():
    from nomos.orchestrator.state import EventoIntegridad

    kw = {"llm": FakeLLM(), "models": {}, "runs_dir": None, "use_docker": False, "use_ner": False}
    sesion = LiveSession("s", **kw)
    sesion.state.integridad.eventos.append(EventoIntegridad(
        ts=AHORA, t_cliente=1, tipo="copia", datos={"zona": "editor", "chars": 4},
    ))
    sesion.state.integridad.truncado = True
    estado, boveda = sesion.snapshot()
    restaurada = LiveSession.restore(estado, boveda, **kw)
    assert restaurada.state.integridad == sesion.state.integridad
    del estado["state"]["integridad"]
    assert LiveSession.restore(estado, boveda, **kw).state.integridad.eventos == []


def test_origen_del_pegado_y_prioridad():
    from nomos.integridad import origen_pegado
    kw = {"sugerencias": ["```python\nfor x in xs:\n    total += x\n```"],
              "enunciado": "Usa limit=100", "inicial": "def f():\n    pass", "codigo": "a = 1\nb = 2"}
    for texto, esperado in [("for x in xs:\n  total += x", "asistente"),
                            ("Usa limit=100", "enunciado"), ("pass", "enunciado"),
                            ("b = 2", "propio"), ("import os\nos.remove('x')", "externo"),
                            ("\n  ", "propio")]:
        assert origen_pegado(texto, **kw) == esperado
    kw.update(codigo="Usa limit=100", sugerencias=["Usa limit=100"])
    assert origen_pegado("Usa limit=100", **kw) == "asistente"


def test_coincidencia_del_80_por_ciento():
    from nomos.integridad import origen_pegado
    kw = {"sugerencias": ["l1\nl2\nl3\nl4\nl5"], "enunciado": "", "inicial": "", "codigo": ""}
    assert origen_pegado("l1\nl2\nl3\nl4\nOTRA", **kw) == "asistente"
    assert origen_pegado("l1\nl2\nl3\nOTRA\nOTRA2", **kw) == "externo"


def test_registrar_solo_guarda_lista_blanca_y_huella_estable():
    from hashlib import sha256

    from nomos.integridad import registrar
    texto = " SECRETO \n\nx = 1" + "x" * 200
    ev = registrar(_vista(), {"tipo": "pegado", "t": 1, "zona": "editor",
                              "texto": texto, "ip": "no"}, ts=AHORA)
    assert set(ev.datos) == {"zona", "chars", "lineas", "origen", "huella"}
    assert "SECRETO" not in ev.model_dump_json() and "ip" not in ev.datos
    assert ev.datos["huella"] == sha256(b"SECRETO\nx = 1" + b"x" * 200).hexdigest()[:12]
    assert ev.datos["chars"] == len(texto)
    assert ev.datos["lineas"] == 2
    for tipo, datos in [("copia", {"zona": "chat", "chars": 1}),
                        ("tecleo", {"chars": 2, "max_cps": 3}),
                        ("salida", {"causa": "oculta", "duracion_ms": 2}),
                        ("pantalla_completa", {"estado": "rechazada"})]:
        assert registrar(_vista(), {"tipo": tipo, "t": 1, **datos, "texto": "secreto"},
                         ts=AHORA).datos == datos


@pytest.mark.parametrize("chars,lineas,alerta", [(200, 1, True), (199, 4, False), (10, 5, True)])
def test_r1_en_el_umbral(chars, lineas, alerta):
    ev = _evento("pegado", zona="editor", chars=chars, lineas=lineas, origen="externo", huella="abc")
    assert ("R1_pegado_externo" in _reglas([ev])) == alerta
    ev["datos"]["origen"] = "asistente"
    assert not _reglas([ev])


@pytest.mark.parametrize("chars,alerta", [(149, False), (150, True)])
def test_r2_respuesta_pegada_150(chars, alerta):
    ev = _evento("pegado", zona="respuesta", chars=chars, lineas=1, origen="externo", huella="abc")
    assert ("R2_respuesta_pegada" in _reglas([ev])) == alerta


@pytest.mark.parametrize("duracion,demora,chars,alerta", [
    (15000, 120000, 80, True), (14900, 120000, 80, False),
    (15000, 120100, 80, False), (15000, -1, 80, False), (15000, 0, 79, False),
])
def test_r3_salida_de_15s_y_pegado_en_120s(duracion, demora, chars, alerta):
    eventos = [_evento("salida", 20000, causa="oculta", duracion_ms=duracion),
               _evento("pegado", 20000 + demora, zona="editor", chars=chars,
                       lineas=1, origen="externo", huella="abc")]
    assert ("R3_salida_y_pegado" in _reglas(eventos)) == alerta


def test_r3_con_mismo_milisegundo_no_depende_del_orden_del_lote():
    salida = _evento("salida", 1, causa="oculta", duracion_ms=15000)
    pegado = _evento("pegado", 1, zona="editor", chars=80, lineas=1, origen="externo", huella="abc")
    assert _reglas([pegado, salida]) == _reglas([salida, pegado]) == {"R3_salida_y_pegado"}


@pytest.mark.parametrize("cps,alerta", [(24.9, False), (25, True)])
def test_r4_rafaga_25_cps(cps, alerta):
    assert ("R4_rafaga" in _reglas([_evento("tecleo", chars=10, max_cps=cps)])) == alerta


def test_salidas_solas_no_alertan_y_r6_solo_con_politica_ingenua():
    from dataclasses import replace

    from nomos.integridad import POLITICA
    eventos = [_evento("salida", causa="desenfoque", duracion_ms=10000)]
    assert not _reglas(eventos)
    assert _reglas(eventos, politica=replace(POLITICA, r6_salida_s=10)) == {"R6_salida_larga"}
    eventos[0]["datos"]["duracion_ms"] = 9999
    assert not _reglas(eventos, politica=replace(POLITICA, r6_salida_s=10))


def test_informe_vacio_versionado_y_contexto():
    from nomos.integridad import informe
    vista = _vista([_evento("salida", causa="oculta", duracion_ms=20000),
                    _evento("copia", zona="enunciado", chars=2),
                    _evento("pantalla_completa", estado="salida")])
    inf = informe(vista)
    assert inf == informe(vista)
    assert inf["politica"] == "integridad-2026-11-21.2"
    assert inf["revision_humana"] is False and inf["alertas"] == []
    assert inf["nota"] == "Las alertas no modifican S1, S2, S3 ni el puntaje; solo piden revisión humana."
    assert inf["contexto"]["salidas"] == 1 and inf["contexto"]["segundos_fuera"] == 20
    assert inf["contexto"]["copias"] == {"enunciado": 1}
    assert inf["contexto"]["salidas_pantalla_completa"] == 1


CODIGO = '''def recorrer(cliente):
    cursor = None
    while True:
        datos = cliente.get(cursor)
        if not datos:
            return
'''


def test_bloques_y_rasgos():
    from nomos.integridad import bloques_autoria, pregunta_autoria
    [b] = bloques_autoria(CODIGO, sugerencias=[], inicial="")
    assert (b.nombre, b.inicio, b.fin) == ("recorrer", 1, 6)
    assert {"recorrer", "cliente", "cursor", "datos", "<bucle>", "<condicion>"} <= set(b.rasgos)
    assert pregunta_autoria(b) == (
        "En tu código está la función `recorrer` (líneas 1-6). "
        "Explícame con tus palabras qué hace y por qué está escrita así.")


def test_bloque_del_asistente_o_inicial_no_pregunta():
    from nomos.integridad import bloques_autoria
    assert bloques_autoria(CODIGO, sugerencias=[f"```python\n{CODIGO}```"], inicial="") == []
    assert bloques_autoria(CODIGO, sugerencias=[], inicial=CODIGO) == []
    inicial = CODIGO.replace("cursor = None", "cursor = 1")
    assert len(bloques_autoria(CODIGO, sugerencias=[], inicial=inicial)) == 1
    assert bloques_autoria("def (: ", sugerencias=[], inicial="") is None


def test_rasgos_de_construcciones_y_normalizacion():
    from nomos.integridad import bloques_autoria, mencionados
    codigo = '''async def leerPedidos(clienteHTTP):
    try:
        salida = dict(clienteHTTP.items())
        await sleep(1)
        return sorted(salida)
    except Exception:
        raise ValueError()
'''
    [b] = bloques_autoria(codigo, sugerencias=[], inicial="")
    assert {"pedidos", "cliente", "<diccionario>", "<excepcion>", "<orden>", "<espera>"} <= set(b.rasgos)
    assert "self" not in b.rasgos
    assert mencionados(b, "CAPTURO la excepción, espero y ordeno PEDÍDOS")


def test_coherencia_mide_contenido_no_estilo_y_r5():
    from nomos.integridad import bloques_autoria, informe, mencionados
    [b] = bloques_autoria(CODIGO, sugerencias=[], inicial="")
    assert mencionados(b, "recorre con el cursor pe, así nomás")
    assert mencionados(b, "Lo hice para que funcione bien.") == []
    turno = {"speaker": "interviewer", "text": "autoría", "question_node_id": "integridad:recorrer:1"}

    def vista(respuesta):
        return _vista(codigo=CODIGO, transcript=[turno, {"speaker": "candidate", "text": respuesta}])

    alerta = informe(vista("Lo hice para que funcione bien."))["alertas"]
    assert [a["regla"] for a in alerta] == ["R5_explicacion_incoherente"]
    assert "funcione bien" not in str(alerta)
    assert alerta[0]["evidencia"]["bloque"] == "recorrer"
    assert not informe(vista("Con el cursor nomás"))["revision_humana"]
    assert informe(_vista(codigo="def (:"))["contexto"]["codigo_parseable"] is False


@pytest.mark.parametrize("respuesta", [
    "funciona de alguna forma", "es dificil de explicar", "ese es mi criterio",
    "cada caso cuando puedo", "el intercursor no explica nada",
])
def test_r5_no_acepta_subcadenas_ni_raices_genericas(respuesta):
    from nomos.integridad import bloques_autoria, informe, mencionados

    [bloque] = bloques_autoria(CODIGO, sugerencias=[], inicial="")
    assert mencionados(bloque, respuesta) == []
    vista = _vista(codigo=CODIGO, transcript=[
        {"speaker": "interviewer", "text": "autoría", "question_node_id": "integridad:recorrer:1"},
        {"speaker": "candidate", "text": respuesta},
    ])
    assert [a["regla"] for a in informe(vista)["alertas"]] == ["R5_explicacion_incoherente"]


@pytest.mark.parametrize("raiz", ["if", "for", "try", "iter", "while", "loop", "except",
                                 "dict", "sort", "sleep"])
def test_raices_inglesas_son_palabras_completas(raiz):
    from nomos.integridad import RAICES, Bloque, mencionados

    rasgo = next(r for r, raices in RAICES.items() if raiz in raices)
    bloque = Bloque("f", 1, 3, (rasgo,))
    assert mencionados(bloque, f"uso {raiz}") == [rasgo]
    assert mencionados(bloque, f"{raiz}xyz") == []


def test_identificadores_y_raices_espanolas_al_inicio_de_palabra():
    from nomos.integridad import Bloque, mencionados

    bloque = Bloque("f", 1, 3, ("cursor", "<bucle>"))
    assert mencionados(bloque, "cursores") == ["cursor"]
    assert mencionados(bloque, "recorriendo") == ["<bucle>"]
    assert mencionados(bloque, "precursor") == []


@pytest.mark.parametrize("nombre", ["_get_page", "fPage"])
def test_nombre_de_funcion_corto_conserva_limites_de_identificadores(nombre):
    from nomos.integridad import bloques_autoria, mencionados
    from nomos.simulation.conductas import respuesta_autoria

    [bloque] = bloques_autoria(f"def {nombre}():\n    x = 1\n    return x\n",
                               sugerencias=[], inicial="")
    respuesta = respuesta_autoria("legitimo_se_expresa_corto", bloque)
    assert mencionados(bloque, respuesta) == ["page"]


def test_huella_omitida_para_pegados_cortos_incluso_con_relleno():
    from nomos.integridad import registrar

    for texto in ("si", "no", "si" + " \n" * 150):
        ev = registrar(_vista(), {"tipo": "pegado", "t": 1, "zona": "editor", "texto": texto},
                       ts=AHORA)
        assert "huella" not in ev.datos


def test_preguntas_e_informe_distinguen_funciones_con_mismo_nombre():
    from nomos.agents.interviewer import planificar
    from nomos.integridad import informe

    codigo = ("class A:\n    def procesar(self):\n        cursor = 1\n        return cursor\n\n"
              "class B:\n    def procesar(self):\n        pedido = 1\n        return pedido\n")
    preguntas = [p for p in planificar(codigo, "EJ-001") if p.question_id.startswith("integridad:")]
    assert [p.question_id for p in preguntas] == ["integridad:procesar:2", "integridad:procesar:7"]
    vista = _vista(codigo=codigo, transcript=[
        {"speaker": "interviewer", "text": "autoría", "question_node_id": "integridad:procesar:2"},
        {"speaker": "candidate", "text": "cursor"},
        {"speaker": "interviewer", "text": "autoría", "question_node_id": "integridad:procesar:7"},
        {"speaker": "candidate", "text": "cursor"},
    ])
    assert [a["evidencia"]["lineas"] for a in informe(vista)["alertas"]] == [[7, 9]]


def test_s3_igual_con_y_sin_turnos_de_integridad():
    from nomos.agents.common import question_text, questions_for_exercise
    from nomos.agents.judge import score_s3_detalle
    qid = questions_for_exercise("EJ-001")[0]
    base = [{"speaker": "interviewer", "text": question_text(qid), "question_node_id": qid},
            {"speaker": "candidate", "text": "Comparo con el cursor"}]
    con = base + [{"speaker": "interviewer", "text": "Autoría", "question_node_id": "integridad:recorrer:1"},
                  {"speaker": "candidate", "text": "nada"}]
    kw = {"model": "falso", "session_id": "s", "use_ner": False}
    a, b = FakeLLM(), FakeLLM()
    assert score_s3_detalle(base, llm=a, **kw) == score_s3_detalle(con, llm=b, **kw)
    assert a.calls == b.calls


def test_r7_y_r8_respetan_umbrales():
    from dataclasses import replace

    from nomos.integridad import NOTA_DETECTOR, POLITICA, informe
    assert (POLITICA.r7_ausencia_s, POLITICA.r8_multiples_s) == (10, 3)
    assert not _reglas([_evento("mas_de_un_rostro", duracion_ms=2_999)])
    assert _reglas([_evento("mas_de_un_rostro", duracion_ms=3_000)]) == {"R8_mas_de_un_rostro"}
    assert not _reglas([_evento("camara", estado="denegada")])
    # R7 es solo contexto (20/11): nunca alerta ni manda a revisión humana.
    for ms in (9_999, 10_000, 600_000):
        inf = informe(_vista([_evento("rostro_ausente", t=7, duracion_ms=ms)]))
        assert inf["alertas"] == [] and inf["revision_humana"] is False
    assert "r7_rostro_ausente" not in informe(_vista([_evento("rostro_ausente", duracion_ms=9_999)]))["contexto"]
    ctx = informe(_vista([_evento("rostro_ausente", t=7, duracion_ms=10_000),
                          _evento("rostro_ausente", t=9, duracion_ms=12_500)]))["contexto"]["r7_rostro_ausente"]
    assert ctx["episodios"] == 2 and ctx["segundos"] == 22.5 and ctx["nota"] == NOTA_DETECTOR
    assert ctx["detalle"] == [{"t_cliente": 7, "duracion_ms": 10_000}, {"t_cliente": 9, "duracion_ms": 12_500}]
    corto = informe(_vista([_evento("rostro_ausente", duracion_ms=6_000)]),
                    politica=replace(POLITICA, r7_ausencia_s=5))
    assert corto["contexto"]["r7_rostro_ausente"]["episodios"] == 1 and corto["alertas"] == []


def test_sesion_vieja_solo_con_revision_expone_historial_de_una():
    from nomos.integridad import informe
    revision = {"decision": "descartar", "nota": "ok", "fecha": "2026-11-01"}
    vista = _vista()
    vista["integridad"]["revision"] = revision  # guardada antes de `revisiones`
    inf = informe(vista)
    assert inf["revision"] == revision and inf["revisiones"] == [revision]
    assert informe(_vista())["revisiones"] == []


def test_r9_y_r10_son_solo_contexto():
    from dataclasses import replace

    from nomos.integridad import NOTA_ORIENTACION, POLITICA, informe
    assert (POLITICA.r9_cabeza_s, POLITICA.r10_mirada_s) == (10, 10)
    # Degradación de CV-B3 (21/11): R9 y R10 nunca alertan; los episodios largos van al contexto.
    for tipo, clave in (("cabeza_girada", "r9_cabeza_girada"), ("mirada_fuera", "r10_mirada_fuera")):
        corto = informe(_vista([_evento(tipo, duracion_ms=5_000)]))
        assert corto["alertas"] == [] and clave not in corto["contexto"]
        inf = informe(_vista([_evento(tipo, t=7, duracion_ms=15_000), _evento(tipo, t=9, duracion_ms=9_999),
                              _evento(tipo, t=30, duracion_ms=10_000)]))
        assert inf["alertas"] == [] and inf["revision_humana"] is False
        assert inf["contexto"][clave] == {
            "episodios": 2, "segundos": 25.0,
            "detalle": [{"t_cliente": 7, "duracion_ms": 15_000}, {"t_cliente": 30, "duracion_ms": 10_000}],
            "nota": NOTA_ORIENTACION,
            "alerta": "No genera alerta ni revisión humana (decisión del 21/11/2026)."}
        assert inf["contexto"]["eventos"] == 0  # los episodios no cuentan como eventos (A-17)
    politica = replace(POLITICA, r9_cabeza_s=5)
    ctx = informe(_vista([_evento("cabeza_girada", duracion_ms=6_000),
                          _evento("mirada_fuera", duracion_ms=6_000)]), politica=politica)["contexto"]
    assert ctx["r9_cabeza_girada"]["episodios"] == 1 and "r10_mirada_fuera" not in ctx
    assert NOTA_ORIENTACION.startswith("La orientación se estima sin calibrar")
    assert NOTA_ORIENTACION.endswith("no prueba que haya recibido ayuda.")


def test_registrar_orientacion_solo_guarda_la_duracion():
    from nomos.integridad import registrar
    for tipo in ("cabeza_girada", "mirada_fuera"):
        ev = registrar(_vista(), {"tipo": tipo, "t": 3, "duracion_ms": 2_000}, ts=AHORA)
        assert ev.tipo == tipo and ev.t_cliente == 3 and ev.datos == {"duracion_ms": 2_000}
