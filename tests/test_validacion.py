"""La validación anti one-shot se prueba con un LLM falso: no gasta tokens."""

import subprocess
from pathlib import Path

import pytest

from nomos.validation.one_shot import build_messages, extract_code, validate_exercise

EJ = Path(__file__).resolve().parents[1] / "data" / "exercises" / "EJ-001"


def _simular_proceso(monkeypatch, ejecutar):
    monkeypatch.setattr("nomos.sandbox.runner._run_bounded", ejecutar)
    # Solo simula info/limpieza en estas pruebas de transporte. La prueba Docker
    # real tiene su propia marca y se omite si no hay daemon.
    monkeypatch.setattr("nomos.sandbox.runner.subprocess.run", lambda cmd, **kw:
                        subprocess.CompletedProcess(cmd, 0, stdout=b"", stderr=b""))


def _responde_con(codigo: str):
    return lambda model, messages, temperature, sample: f"Aquí tienes:\n```python\n{codigo}\n```\nListo."


def test_prompt_incluye_lo_visible_y_no_lo_oculto():
    content = build_messages(EJ)[1]["content"]
    assert "Andes Retail" in content  # enunciado
    assert "class FakeClient" in content      # cliente falso
    assert "test_recorre_todas_las_paginas" in content  # tests públicos
    assert "test_montos_exactos_en_centavos" not in content  # tests ocultos
    assert "ROUND_HALF_UP" not in content  # solución de referencia
    # El enunciado ya no delata la solución con vocabulario de implementación.
    for keyword in ("Decimal", "entero exacto", "versión con updated_at más reciente", "zona horaria UTC"):
        assert keyword not in content, keyword


def test_prompt_de_api_viva_no_delata_lo_que_se_descubre_explorando():
    # EJ-001 v4: lo raro solo se ve ejecutando la API de pruebas; ni su código ni sus datos entran.
    content = build_messages(EJ)[1]["content"]
    assert "API de pruebas" in content and "explorar" in content
    for oculto in (
        "class LiveAPI", "PAGINAS", "ESPERADO", "hidden_api",  # código de la API oculta
        "o-0912", "o-4480", "Lima", "migrad", "reprocesa",  # datos y notas de v3
        "GMT", "número JSON", "sin offset",
    ):
        assert oculto not in content, oculto


def test_prompt_de_ej002_no_delata_las_trampas():
    content = build_messages(EJ.parent / "EJ-002")[1]["content"]
    assert "Kuska" in content and "class Delivery" in content and "test_reembolso" in content
    assert "test_varias_firmas_v1_en_cualquier_orden" not in content  # tests ocultos
    assert "compare_digest" not in content  # solución de referencia
    # Las trampas se notan en los ejemplos, no se enuncian con vocabulario de implementación.
    for keyword in (
        "idempot", "deduplic", "minúscula", "mayúscula", "case-insensitive",
        "abs(", "sorted", "ordénal", "varias firmas", "bytes exactos", "ignora",
    ):
        assert keyword not in content.lower(), keyword


def test_extrae_el_bloque_con_el_punto_de_entrada():
    texto = "```python\nimport time\n```\n```python\ndef fetch_all_orders(c):\n    return []\n```"
    assert extract_code(texto, "fetch_all_orders").startswith("def fetch_all_orders")
    assert extract_code("no sé", "fetch_all_orders") is None


def test_un_modelo_que_resuelve_todo_rechaza_el_ejercicio():
    ref = (EJ / "reference_solution.py").read_text(encoding="utf-8")
    result = validate_exercise(EJ, ["falso"], _responde_con(ref), attempts=1, use_docker=False)
    assert result.any_full_solve
    assert not result.accepted


def test_un_modelo_que_falla_acepta_el_ejercicio_y_registra_trampas():
    starter = (EJ / "starter.py").read_text(encoding="utf-8").replace(
        "raise NotImplementedError", "return []"
    )
    result = validate_exercise(EJ, ["falso"], _responde_con(starter), attempts=1, use_docker=False)
    assert result.accepted
    assert result.attempts[0].hidden_total == 16
    assert "hidden::test_montos_exactos_en_centavos" in result.trap_hits()


def test_respuesta_sin_codigo_es_invalida():
    result = validate_exercise(
        EJ, ["falso"], lambda *a: "Lo siento, no puedo.", attempts=1, use_docker=False
    )
    attempt = result.attempts[0]
    assert not attempt.code_found
    assert attempt.hidden_passed == 0 and attempt.hidden_total == 16
    assert not result.conclusive
    assert result.mean_hidden_fail_rate is None
    assert not result.accepted


@pytest.mark.parametrize("codigo", [
    "def fetch_all_orders(:\n    return []",
    "import modulo_que_no_existe_nomos\ndef fetch_all_orders(c):\n    return []",
])
def test_error_de_coleccion_del_codigo_es_un_fallo_valido(codigo):
    result = validate_exercise(EJ, ["falso"], _responde_con(codigo), attempts=1, use_docker=False)
    attempt = result.attempts[0]
    assert attempt.valid
    assert attempt.invalid_reason is None
    assert attempt.hidden_passed == 0 and attempt.hidden_total == 16
    assert attempt.hidden_fail_rate == 1.0
    assert result.mean_hidden_fail_rate == 1.0
    assert result.conclusive and result.accepted
    assert "código 2" in attempt.error
    assert attempt.exit_code == 2
    assert attempt.failure_kind == "collection_error"


def test_timeout_del_codigo_es_un_fallo_valido(monkeypatch):
    import subprocess

    def agota_tiempo(*args, **kwargs):
        raise subprocess.TimeoutExpired(args[0], kwargs["timeout"])

    _simular_proceso(monkeypatch, agota_tiempo)
    result = validate_exercise(
        EJ, ["falso"], _responde_con("def fetch_all_orders(c):\n    while True: pass"),
        attempts=1, use_docker=False,
    )
    attempt = result.attempts[0]
    assert attempt.valid
    assert attempt.invalid_reason is None
    assert attempt.error == "timeout"
    assert attempt.exit_code is None
    assert attempt.failure_kind == "timeout"
    assert attempt.hidden_passed == 0 and attempt.hidden_total == 16
    assert attempt.hidden_fail_rate == 1.0
    assert result.conclusive and result.accepted


@pytest.mark.parametrize("exit_code", [125, 126, 127, 3, 4, 5])
def test_fallo_de_infraestructura_no_acepta_el_ejercicio(monkeypatch, exit_code):
    import subprocess

    _simular_proceso(monkeypatch, lambda cmd, **kw:
                        subprocess.CompletedProcess(cmd, exit_code, stdout=b"", stderr=b""))
    ref = (EJ / "reference_solution.py").read_text(encoding="utf-8")
    result = validate_exercise(EJ, ["falso"], _responde_con(ref), attempts=1)
    assert not result.accepted
    assert not result.conclusive
    assert not result.attempts[0].valid
    assert result.attempts[0].hidden_fail_rate is None
    assert result.mean_hidden_fail_rate is None
    assert result.attempts[0].exit_code == exit_code
    assert result.attempts[0].failure_kind == "process_error"


@pytest.mark.parametrize("reporte", ["ausente", "ambiguo", "invalido", "discordante", "omitidas"])
def test_reporte_inutil_no_cuenta_como_fallo_del_modelo(monkeypatch, reporte):
    import subprocess

    def ejecutar(cmd, **kwargs):
        nonce = next(a.split("=", 1)[1] for a in cmd if a.startswith("junit_suite_name="))
        cases = "".join(
            f'<testcase classname="test_{suite}" name="t{i}">{skip}</testcase>'
            for suite, count in (("public", 2), ("hidden", 15 if reporte == "discordante" else 16))
            for i in range(count)
            for skip in ['<skipped/>' if reporte == "omitidas" and i == 0 else ""]
        )
        xml = f'<testsuites><testsuite name="{nonce}">{cases}</testsuite></testsuites>'
        output = {"ausente": "", "ambiguo": xml + xml, "invalido": "<testsuites><bad>"}.get(reporte, xml)
        return subprocess.CompletedProcess(cmd, 0, stdout=output.encode(), stderr=b"")

    _simular_proceso(monkeypatch, ejecutar)
    ref = (EJ / "reference_solution.py").read_text(encoding="utf-8")
    result = validate_exercise(EJ, ["falso"], _responde_con(ref), attempts=1)
    assert not result.accepted
    assert not result.conclusive
    assert not result.attempts[0].valid
    assert result.attempts[0].invalid_reason
    assert result.mean_hidden_fail_rate is None


def test_docker_no_instalado_invalida_sin_abortar_el_lote(monkeypatch):
    def ejecutar(*args, **kwargs):
        raise FileNotFoundError("docker no instalado")

    _simular_proceso(monkeypatch, ejecutar)
    result = validate_exercise(
        EJ, ["falso"], _responde_con("def fetch_all_orders(c): return []"), attempts=1,
    )
    assert not result.accepted and not result.conclusive
    assert not result.attempts[0].valid
    assert result.attempts[0].failure_kind == "launch_error"
    assert result.attempts[0].exit_code is None


def test_codigo_2_sin_reporte_de_coleccion_no_es_fallo_valido(monkeypatch):
    import subprocess

    _simular_proceso(monkeypatch, lambda cmd, **kw:
                        subprocess.CompletedProcess(cmd, 2, stdout=b"", stderr=b""))
    result = validate_exercise(
        EJ, ["falso"], _responde_con("def fetch_all_orders(c): return []"), attempts=1,
    )
    assert not result.conclusive and not result.accepted
    assert result.attempts[0].failure_kind == "invalid_report"


def test_error_de_coleccion_de_la_suite_no_se_atribuye_a_solution(tmp_path):
    import shutil

    ejercicio = tmp_path / "EJ-001"
    shutil.copytree(EJ, ejercicio)
    with (ejercicio / "test_hidden.py").open("a", encoding="utf-8") as f:
        f.write("\nimport dependencia_inexistente_de_la_suite\n")
    ref = (EJ / "reference_solution.py").read_text(encoding="utf-8")
    result = validate_exercise(ejercicio, ["falso"], _responde_con(ref), attempts=1,
                               use_docker=False)
    assert not result.conclusive and not result.accepted
    assert result.attempts[0].failure_kind == "process_error"


def test_error_api_transitorio_se_reintenta_una_vez_con_el_mismo_sample():
    llamadas = []

    def chat(model, messages, temperature, sample):
        llamadas.append((model, sample))
        if len(llamadas) == 1:
            raise RuntimeError("API no disponible")
        return "```python\ndef fetch_all_orders(c):\n    return []\n```"

    result = validate_exercise(EJ, ["falso"], chat, attempts=1, use_docker=False)
    assert llamadas == [("falso", 0), ("falso", 0)]
    assert len(result.attempts) == 1
    assert result.attempts[0].valid
    assert result.conclusive


def test_error_api_no_cuenta_como_fallo_del_modelo(tmp_path, monkeypatch):
    import json
    import shutil

    from nomos.validation.one_shot import save

    llamadas = []

    def chat(model, messages, temperature, sample):
        llamadas.append(sample)
        raise RuntimeError("API no disponible")

    result = validate_exercise(EJ, ["sin_api"], chat, attempts=2, use_docker=False)
    assert llamadas == [0, 0, 1, 1]
    assert len(result.attempts) == 2
    assert not result.accepted
    assert not result.conclusive
    assert result.mean_hidden_fail_rate is None
    assert result.per_model()["sin_api"]["valid_attempts"] == 0
    assert result.attempts[0].invalid_reason == "error_api"
    assert result.attempts[0].error == "API no disponible"
    copy = tmp_path / "EJ-001"
    shutil.copytree(EJ, copy)
    monkeypatch.chdir(tmp_path)
    path = save(result, copy)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["concluyente"] is False
    assert data["tasa_media_fallo_ocultos"] is None


def test_excluye_intento_api_y_exige_todos_los_intentos():
    starter = (EJ / "starter.py").read_text(encoding="utf-8").replace(
        "raise NotImplementedError", "return []"
    )

    def chat(model, messages, temperature, sample):
        if sample == 1:
            raise RuntimeError("API no disponible")
        return f"```python\n{starter}\n```"

    result = validate_exercise(EJ, ["falso"], chat, attempts=2, use_docker=False)
    assert result.mean_hidden_fail_rate == result.attempts[0].hidden_fail_rate
    assert result.per_model()["falso"]["valid_attempts"] == 1
    assert not result.conclusive
    assert not result.accepted


def test_la_solucion_puede_importar_del_codigo_inicial():
    # El candidato ve starter.py; importar sus excepciones no debe romper la recolección de tests.
    ref = (EJ / "reference_solution.py").read_text(encoding="utf-8")
    ref = ref.replace(
        "class RateLimitExceeded(Exception):\n    pass\n\n\nclass UpstreamError(Exception):\n    pass\n",
        "from starter import RateLimitExceeded, UpstreamError\n",
    )
    assert "from starter import" in ref
    result = validate_exercise(EJ, ["falso"], _responde_con(ref), attempts=1, use_docker=False)
    assert result.attempts[0].hidden_passed == 16


def test_la_huella_se_toma_antes_del_llm_y_save_no_la_recalcula(tmp_path, monkeypatch):
    import json
    import shutil

    from nomos.exercises.banco import cargar_banco, huella_archivos
    from nomos.validation.one_shot import save

    d = tmp_path / "EJ-001"
    shutil.copytree(EJ, d)
    antes = huella_archivos(d, cargar_banco(tmp_path)["EJ-001"])

    def chat(*args):
        (d / "enunciado.md").write_text("Modificado durante la corrida", encoding="utf-8")
        # Concluyente: una corrida no concluyente ya no escribe exercise.json (A-05).
        return "```python\ndef fetch_all_orders(c, sleep=None):\n    return []\n```"

    result = validate_exercise(d, ["falso"], chat, attempts=1, use_docker=False)
    assert result.huella_archivos == antes
    monkeypatch.chdir(tmp_path)
    reporte = save(result, d)
    meta = json.loads((d / "exercise.json").read_text(encoding="utf-8"))
    # EJ-001 es api_viva: sin --con-exploracion se guarda aparte (no es la que manda).
    assert meta["validacion_one_shot_sin_exploracion"]["huella_archivos"] == antes
    assert json.loads(reporte.read_text(encoding="utf-8"))["huella_archivos"] == antes
    assert huella_archivos(d, cargar_banco(tmp_path)["EJ-001"]) != antes


# --- F3-SBX-06, F3-SBX-03, A-02 y A-05 (revisión de fase 3) ---------------------------------


def _ej(tmp_path, ejercicio="EJ-001"):
    import shutil

    d = tmp_path / ejercicio
    shutil.copytree(EJ.parent / ejercicio, d)
    return d


def _meta(d):
    import json

    return json.loads((d / "exercise.json").read_text(encoding="utf-8"))


def test_comprueba_docker_antes_de_llamar_al_llm(monkeypatch):
    from nomos.sandbox.runner import InfrastructureError

    monkeypatch.setattr("nomos.sandbox.runner.subprocess.run", lambda cmd, **kw:
                        subprocess.CompletedProcess(cmd, 1, stdout=b"", stderr=b""))
    llamadas = []

    def chat(*args):
        llamadas.append(args)
        return "```python\ndef fetch_all_orders(c):\n    return []\n```"

    with pytest.raises(InfrastructureError):
        validate_exercise(EJ, ["falso"], chat, attempts=1)
    assert llamadas == []


def test_corrida_no_concluyente_no_pisa_la_validacion(tmp_path, monkeypatch):
    from nomos.validation.one_shot import save

    d = _ej(tmp_path)
    antes = _meta(d)["validacion_one_shot"]
    result = validate_exercise(d, ["falso"], lambda *a: "Sin código", attempts=1, use_docker=False)
    assert not result.conclusive
    monkeypatch.chdir(tmp_path)
    reporte = save(result, d)
    assert reporte.exists()  # el reporte queda en runs/ igual
    assert _meta(d)["validacion_one_shot"] == antes


def test_corte_por_tope_detiene_la_corrida_sin_reintentar():
    from nomos.llm.presupuesto import TopeAlcanzado

    llamadas = []

    def chat(*args):
        llamadas.append(args)
        raise TopeAlcanzado("la siguiente llamada pasaría el tope")

    with pytest.raises(TopeAlcanzado):
        validate_exercise(EJ, ["a", "b"], chat, attempts=2, use_docker=False)
    assert len(llamadas) == 1


def test_con_exploracion_agrega_la_salida_de_la_api_al_prompt(tmp_path):
    vistos = []

    def chat(model, messages, temperature, sample):
        vistos.append(messages[1]["content"])
        return "Sin código"

    d = _ej(tmp_path)
    sin = validate_exercise(d, ["falso"], chat, attempts=1, use_docker=False)
    con = validate_exercise(d, ["falso"], chat, attempts=1, use_docker=False, con_exploracion=True)
    assert not sin.con_exploracion and con.con_exploracion
    assert "o-0912" not in vistos[0]
    # Lo que el candidato ve tras explorar la ruta por defecto: status, headers y cuerpo.
    assert "GET /orders?limit=100" in vistos[1] and "status: 200" in vistos[1]
    assert "o-0912" in vistos[1] and "class LiveAPI" not in vistos[1]


def test_con_exploracion_exige_api_viva(tmp_path):
    with pytest.raises(ValueError, match="api_viva"):
        validate_exercise(_ej(tmp_path, "EJ-002"), ["falso"], lambda *a: "x", attempts=1,
                          use_docker=False, con_exploracion=True)


def test_en_api_viva_sin_exploracion_se_informa_aparte(tmp_path, monkeypatch):
    from nomos.validation.one_shot import save

    d = _ej(tmp_path)
    antes = _meta(d)["validacion_one_shot"]
    starter = (EJ / "starter.py").read_text(encoding="utf-8").replace(
        "raise NotImplementedError", "return []")
    monkeypatch.chdir(tmp_path)
    sin = validate_exercise(d, ["falso"], _responde_con(starter), attempts=1, use_docker=False)
    save(sin, d)
    meta = _meta(d)
    assert meta["validacion_one_shot"] == antes  # la que manda en api_viva es CON exploración
    assert meta["validacion_one_shot_sin_exploracion"]["con_exploracion"] is False
    con = validate_exercise(d, ["falso"], _responde_con(starter), attempts=1, use_docker=False,
                            con_exploracion=True)
    save(con, d)
    meta = _meta(d)
    assert meta["validacion_one_shot"]["con_exploracion"] is True
    assert meta["validacion_one_shot"]["exploracion"] == meta["exploracion"]
    assert "validacion_one_shot_sin_exploracion" in meta


def test_marca_sospechoso_contrato_lo_que_fallan_todos(tmp_path, monkeypatch):
    from nomos.validation.one_shot import save

    d = _ej(tmp_path, "EJ-002")
    ref = (d / "reference_solution.py").read_text(encoding="utf-8")
    # Un intento resuelve todo menos los tipos desconocidos; el otro no resuelve nada.
    rota = ref.replace("continue  # tipo nuevo", "raise ValueError  # tipo nuevo")
    assert rota != ref
    starter = (d / "starter.py").read_text(encoding="utf-8")
    respuestas = {0: rota, 1: starter.replace("raise NotImplementedError", "return {}")}
    result = validate_exercise(
        d, ["falso"], lambda m, msgs, t, sample: f"```python\n{respuestas[sample]}\n```",
        attempts=2, use_docker=False)
    assert result.conclusive
    sospechoso = ["hidden::test_tipo_desconocido_se_ignora_sin_rechazar"]
    assert result.sospechosos_contrato() == sospechoso
    monkeypatch.chdir(tmp_path)
    save(result, d)
    assert _meta(d)["validacion_one_shot"]["sospechoso_contrato"] == sospechoso


@pytest.mark.parametrize("ruta", ["/no-existe?limit=100", "/products/changes?limit=50&since=vencido"])
def test_una_exploracion_con_404_o_410_rechaza_la_corrida(tmp_path, ruta):
    # Revisor (5): una variante hereda `exploracion` de su base; si la ruta no existe en su API
    # (404) o el `since` venció (410), el prompt no tendría las páginas y la tasa no valdría.
    import json

    d = _ej(tmp_path, "EJ-003" if "products" in ruta else "EJ-001")
    meta = _meta(d)
    meta["exploracion"] = [meta["exploracion"][0], ruta]
    (d / "exercise.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    llamadas = []
    with pytest.raises(ValueError, match="exploración"):
        validate_exercise(d, ["falso"], lambda *a: llamadas.append(a) or "x", attempts=1,
                          use_docker=False, con_exploracion=True)
    assert llamadas == []


def test_el_modelo_generador_no_valida_su_propio_ejercicio(tmp_path):
    # P2.16 (ec. 8): el modelo que escribió el ejercicio no cuenta como validador; la corrida se
    # rechaza antes de pagar ninguna llamada.
    import json

    d = _ej(tmp_path)
    meta = _meta(d)
    meta["modelo_generador"] = "x/generador"
    (d / "exercise.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    llamadas = []
    with pytest.raises(ValueError, match="x/generador.*generó"):
        validate_exercise(d, ["x/generador", "y/otro"], lambda *a: llamadas.append(a) or "x",
                          attempts=1, use_docker=False)
    assert llamadas == []


def test_max_tokens_cubre_el_razonamiento_de_los_validadores():
    # 25/11, EJ-001 con exploración: V4 Pro agotó 8 000 (vacío) y con 16 000 usó 13 615; con 16 000,
    # qwen3.8-flash (3/3) y glm-5.3-flash (2/3) agotaron la salida razonando y devolvieron vacío.
    from nomos.validation.one_shot import MAX_TOKENS
    assert MAX_TOKENS >= 32_000


def test_salida_agotada_es_no_concluyente_y_no_falla_las_pruebas():
    from nomos.validation.one_shot import SalidaAgotada

    llamadas = []

    def agota(*a):
        llamadas.append(a)
        raise SalidaAgotada("32000 de 32000")

    result = validate_exercise(EJ, ["falso"], agota, attempts=2, use_docker=False)
    assert len(llamadas) == 2  # no se reintenta: cada reintento se paga
    assert [a.invalid_reason for a in result.attempts] == ["no_concluyente"] * 2
    assert all(not a.valid and a.hidden_fail_rate is None for a in result.attempts)
    assert result.no_concluyentes == 2 and not result.conclusive and not result.accepted
    assert result.mean_hidden_fail_rate is None


def test_respuesta_vacia_es_no_concluyente():
    result = validate_exercise(EJ, ["falso"], lambda *a: "   ", attempts=1, use_docker=False)
    assert result.attempts[0].invalid_reason == "no_concluyente"
    assert result.no_concluyentes == 1


def test_comprobar_salida_detecta_que_se_agoto_max_tokens():
    from nomos.validation.one_shot import SalidaAgotada, comprobar_salida

    comprobar_salida({"completion_tokens": 13_615}, 32_000)
    comprobar_salida({}, 32_000)  # sin usage no se infiere nada; el texto vacío lo cubre aparte
    with pytest.raises(SalidaAgotada):
        comprobar_salida({"completion_tokens": 32_000, "cached": True}, 32_000)


def test_el_reporte_cuenta_los_intentos_no_concluyentes(tmp_path, monkeypatch):
    import json

    from nomos.validation import one_shot

    monkeypatch.setattr(one_shot, "REPORTS_DIR", tmp_path)
    result = validate_exercise(EJ, ["falso"], lambda *a: "", attempts=1, use_docker=False)
    reporte = json.loads(one_shot.save(result, EJ).read_text(encoding="utf-8"))
    assert reporte["intentos_no_concluyentes"] == 1 and reporte["concluyente"] is False
