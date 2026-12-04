"""B2 en modo determinista: guiones fijos y LLM falso, sin tokens, sin Docker, sin NER.

Con el LLM falso el juez da siempre el mismo nivel, así que S2 y S3 no discriminan: aquí se
prueba que cada persona completa su sesión, que el log la distingue y que S1 ordena a las
personas. La recuperación real del nivel se mide con la corrida con LLMs.
"""

import json

import pytest

from nomos.orchestrator.demo import DEMO_CV, FakeLLM
from nomos.simulation.personas import (
    GUIONES,
    PERSONAS,
    PoliticaLLM,
    variantes_de_codigo,
)
from nomos.simulation.runner import recuperacion, simular_sesion, spearman

MODELOS = dict.fromkeys(("anonymizer", "assistant", "judge"), "falso")


def _correr(persona_id, ejercicio="EJ-001", **kwargs):
    return simular_sesion(
        PERSONAS[persona_id], ejercicio, session_id=f"t-{persona_id}-{ejercicio}", cv=DEMO_CV,
        llm=FakeLLM(), models=MODELOS, use_docker=False, use_ner=False, **kwargs,
    )


@pytest.fixture(scope="module")
def ej001():
    return {pid: _correr(pid) for pid in PERSONAS}


def test_todas_las_personas_tienen_guion_y_respuestas():
    assert set(GUIONES) == set(PERSONAS)


@pytest.mark.parametrize("ejercicio", ["EJ-001", "EJ-002", "EJ-003"])
def test_las_variantes_de_codigo_aplican_y_son_distintas(ejercicio):
    v = variantes_de_codigo(ejercicio)
    assert len({v["referencia"], v["ingenua"], v["novato"]}) == 3


def test_cada_persona_completa_su_sesion(ej001):
    for r in ej001.values():
        assert 0.0 <= r.puntaje <= 1.0
        assert r.preguntas >= 1


def test_s1_ordena_a_las_personas(ej001):
    # Mismo código correcto: todos los tests pasan, así que S1 = 0.8 + 0.2 · calidad ≥ 0.8.
    assert ej001["usa_bien_ia"].s1 == ej001["sin_ia"].s1 >= 0.8
    assert ej001["usa_bien_ia"].s1 > ej001["copia_y_pega"].s1 > ej001["novato"].s1


def test_el_log_distingue_a_las_personas(ej001):
    m = {pid: r.metricas for pid, r in ej001.items()}
    # Copia y pega: todo el código vino de la IA y nunca lo probó.
    assert m["copia_y_pega"]["proporcion_codigo_ia"] == 1.0
    assert m["copia_y_pega"]["aceptaciones_verificadas"] == 0
    assert m["copia_y_pega"]["ejecuciones_tests"] == 0
    # Usa bien la IA: explora la API viva, rechaza una sugerencia y prueba lo que acepta.
    assert m["usa_bien_ia"]["exploraciones"] >= 1
    assert m["usa_bien_ia"]["rechazadas"] == 1
    assert m["usa_bien_ia"]["aceptaciones_verificadas"] == 1
    # Sin IA: ni un prompt ni código pegado.
    assert m["sin_ia"]["prompts"] == 0
    assert m["sin_ia"]["proporcion_codigo_ia"] == 0.0


def test_las_respuestas_cortas_disparan_repreguntas(ej001):
    # La heurística de A4 sin LLM considera pobres las respuestas de menos de 8 palabras.
    assert ej001["fuerte_se_expresa_mal"].preguntas > ej001["sin_ia"].preguntas
    assert ej001["novato"].preguntas > ej001["sin_ia"].preguntas


def test_con_el_juez_falso_s2_y_s3_no_discriminan(ej001):
    rep = recuperacion(list(ej001.values()))
    assert rep["spearman_nivel"]["s2"] is None and rep["spearman_nivel"]["s3"] is None
    assert rep["spearman_nivel"]["s1"] > 0.8
    # P1.26: el P común usa S1 y S3 para todos; con S3 constante del juez falso, P ordena igual que S1.
    assert rep["spearman_nivel"]["puntaje"] == rep["spearman_nivel"]["s1"]


@pytest.mark.parametrize("ejercicio", ["EJ-001", "EJ-002", "EJ-003"])
def test_b2_nivel5_con_ia_no_queda_bajo_nivel4_sin_ia(ejercicio):
    # P1.26: con el P común, usar bien la IA ya no puede dejar a nivel 5 por debajo de nivel 4.
    r = {pid: _correr(pid, ejercicio) for pid in ("usa_bien_ia", "sin_ia")}
    assert r["usa_bien_ia"].s2 is not None and r["sin_ia"].s2 is None
    assert r["usa_bien_ia"].puntaje >= r["sin_ia"].puntaje - 1e-9


def test_en_modo_clasico_no_se_explora():
    r = _correr("usa_bien_ia", "EJ-002")
    assert r.metricas["exploraciones"] == 0


def test_spearman():
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == 1.0
    assert spearman([1, 2, 3, 4], [40, 30, 20, 10]) == -1.0
    assert spearman([1, 1, 2, 2], [1, 2, 3, 4]) == pytest.approx(0.894, abs=1e-3)
    assert spearman([1, 2, 3], [5, 5, 5]) is None


class GuionLLM(FakeLLM):
    """LLM falso que además actúa al candidato con una lista fija de acciones JSON."""

    def __init__(self, acciones):
        super().__init__()
        self.acciones = list(acciones)

    def chat(self, *, role, model, messages, json_mode=False, session_id=None):
        if role == "simulated_candidate":
            self.calls.append({"role": role, "model": model, "messages": messages})
            if not json_mode:
                return "Comparo instantes en UTC y lo comprobé explorando la API de pruebas con cuidado."
            return self.acciones.pop(0) if self.acciones else json.dumps({"accion": "entregar"})
        return super().chat(role=role, model=model, messages=messages, json_mode=json_mode, session_id=session_id)


def test_politica_llm_ejecuta_las_acciones_y_reintenta_el_json_invalido():
    ref = variantes_de_codigo("EJ-001")["referencia"]
    llm = GuionLLM([
        "esto no es json",
        json.dumps({"accion": "explorar", "ruta": "/orders", "params": {"limit": 100}}),
        json.dumps({"accion": "prompt", "texto": "¿Cómo pagino?"}),
        json.dumps({"accion": "editar", "codigo": ref}),
        json.dumps({"accion": "tests"}),
        json.dumps({"accion": "entregar"}),
    ])
    persona = PERSONAS["usa_bien_ia"]
    r = simular_sesion(
        persona, "EJ-001", session_id="t-llm", cv=DEMO_CV, llm=llm, models=MODELOS,
        politica=PoliticaLLM(persona, llm, "falso"), use_docker=False, use_ner=False,
    )
    assert r.s1 >= 0.8  # pasa todos los tests; el resto depende de la calidad
    assert r.metricas["exploraciones"] == 1 and r.metricas["prompts"] == 1
    # El candidato simulado nunca recibe el CV: solo el enunciado, su código y lo que le pasó.
    candidato = [c for c in llm.calls if c["role"] == "simulated_candidate"]
    assert candidato and all("Quispe" not in json.dumps(c["messages"]) for c in candidato)


def test_politica_llm_entrega_si_el_json_falla_dos_veces():
    llm = GuionLLM(["mal", "peor"])
    persona = PERSONAS["novato"]
    accion = PoliticaLLM(persona, llm, "falso").siguiente({"modo": "api_viva"})
    assert accion == {"accion": "entregar"}


class _ContarRoles(FakeLLM):
    def __init__(self):
        super().__init__()
        self.roles = []

    def chat(self, **kw):
        self.roles.append(kw["role"])
        return super().chat(**kw)


def test_b2_con_a1_local_no_manda_el_cv_a_un_llm():
    llm = _ContarRoles()
    simular_sesion(PERSONAS["sin_ia"], "EJ-001", session_id="t-a1", cv=DEMO_CV, llm=llm,
                   models=MODELOS, use_docker=False, use_ner=False, a1_local=True)
    assert "anonymizer" not in llm.roles and "judge" in llm.roles


class _Cobra:
    def __init__(self, costo):
        self.costo, self.ultimo_usage = costo, None

    def chat(self, **kw):
        self.ultimo_usage = {"cost": self.costo, "cached": False}
        return "ok"


def test_tope_usd_corta_cuando_lo_gastado_pasa_el_tope():
    from nomos.llm.presupuesto import TopeAlcanzado
    from nomos.simulation.runner import TopeUSD

    llm = TopeUSD(_Cobra(0.6), tope_usd=1.0)
    assert llm.chat(role="judge") == "ok"
    with pytest.raises(TopeAlcanzado):
        llm.chat(role="judge")
    with pytest.raises(TopeAlcanzado):  # ya pasado: no vuelve a llamar
        llm.chat(role="judge")
    assert llm.gastado == pytest.approx(1.2)


def test_tope_usd_corta_si_una_llamada_paga_no_informa_costo():
    from nomos.llm.presupuesto import TopeAlcanzado
    from nomos.simulation.runner import TopeUSD

    with pytest.raises(TopeAlcanzado):
        TopeUSD(_Cobra(None), tope_usd=1.0).chat(role="judge")


def test_tope_usd_alcanzado_justo_no_deja_pasar_otra_llamada():
    from nomos.llm.presupuesto import TopeAlcanzado
    from nomos.simulation.runner import TopeUSD

    cobra = _Cobra(0.5)
    llm = TopeUSD(cobra, tope_usd=1.0)
    llm.chat(role="judge")
    llm.chat(role="judge")  # 1.0: igual al tope, no lo pasa
    cobra.costo = None  # si la tercera llamada saliera, cortaría por otro motivo
    with pytest.raises(TopeAlcanzado, match="tope"):
        llm.chat(role="judge")
    assert cobra.ultimo_usage["cost"] == 0.5  # la tercera no llegó al LLM


class _Cache(_Cobra):
    def chat(self, **kw):
        self.ultimo_usage = {"cached": True}
        return "de caché"


def test_tope_usd_no_corta_por_una_respuesta_de_cache_sin_costo():
    from nomos.simulation.runner import TopeUSD

    llm = TopeUSD(_Cache(None), tope_usd=1.0)
    assert llm.chat(role="judge") == "de caché" and llm.gastado == 0.0


def test_el_candidato_simulado_tiene_max_tokens_fijo():
    from nomos.llm.client import POR_ROL

    assert POR_ROL["simulated_candidate"]["max_tokens"] > 0


def test_b2_guarda_lo_parcial_si_salta_el_tope(tmp_path, monkeypatch):
    import sys

    from nomos.llm.presupuesto import TopeAlcanzado
    from nomos.simulation import __main__ as cli

    real, llamadas = cli.simular_sesion, []

    def una_y_corta(*a, **kw):
        llamadas.append(1)
        if len(llamadas) > 1:
            raise TopeAlcanzado("gastado USD 1.2 > tope USD 1.0")
        return real(*a, **kw)

    monkeypatch.setattr(cli, "simular_sesion", una_y_corta)
    out = tmp_path / "b2.jsonl"
    monkeypatch.setattr(sys, "argv", ["b2", "--determinista", "--personas", "sin_ia",
                                      "--por-persona", "2", "--out", str(out)])
    with pytest.raises(SystemExit) as fin:
        cli.main()
    assert fin.value.code == 3
    assert len(out.read_text(encoding="utf-8").splitlines()) == 1
    assert json.loads(out.with_suffix(".resumen.json").read_text(encoding="utf-8"))["cortada_por_tope"]


class SinMemoriaLLM(FakeLLM):
    """Candidato falso que, como el modelo real del piloto B2, solo actúa sobre lo que ve en el
    mensaje: sin el enunciado no sabe qué escribir y sin historial no recuerda que ya exploró."""

    def __init__(self, codigo):
        super().__init__()
        self.codigo = codigo

    def chat(self, *, role, model, messages, json_mode=False, session_id=None):
        if role != "simulated_candidate":
            return super().chat(role=role, model=model, messages=messages, json_mode=json_mode,
                                session_id=session_id)
        if not json_mode:
            return "Comparo instantes en UTC y lo comprobé explorando la API de pruebas con cuidado."
        ctx = json.loads(messages[1]["content"])
        sabe_la_tarea = len(ctx.get("enunciado", "")) > 50
        hechas = [h["accion"] for h in ctx.get("historial", [])]
        if not sabe_la_tarea or "explorar" not in hechas:
            return json.dumps({"accion": "explorar", "ruta": "/orders" if sabe_la_tarea else "/"})
        if "editar" not in hechas:
            return json.dumps({"accion": "editar", "codigo": self.codigo})
        return json.dumps({"accion": "entregar"})


def test_politica_llm_ve_el_enunciado_y_su_historial_en_cada_paso():
    """Piloto B2 (27/11, hora de Perú): sin enunciado ni historial tras el paso 0, el candidato exploró 15
    veces y entregó sin código (S1 = 0)."""
    llm = SinMemoriaLLM(variantes_de_codigo("EJ-001")["referencia"])
    persona = PERSONAS["usa_bien_ia"]
    r = simular_sesion(
        persona, "EJ-001", session_id="t-memoria", cv=DEMO_CV, llm=llm, models=MODELOS,
        politica=PoliticaLLM(persona, llm, "falso"), use_docker=False, use_ner=False,
    )
    assert r.metricas["exploraciones"] == 1
    assert r.s1 >= 0.8


class AsistenteMudoLLM(GuionLLM):
    """A3 que responde vacío, como Haiku 5.5 cuando el razonamiento agota `max_tokens`."""

    def chat(self, *, role, model, messages, json_mode=False, session_id=None):
        if role == "assistant":
            return ""
        return super().chat(role=role, model=model, messages=messages, json_mode=json_mode,
                            session_id=session_id)


def test_una_respuesta_vacia_de_a3_queda_en_las_metricas():
    """Piloto B2 3 (27/11): las 13 respuestas de A3 llegaron vacías y nada lo registró."""
    llm = AsistenteMudoLLM([json.dumps({"accion": "prompt", "texto": "¿Cómo pagino?"})])
    persona = PERSONAS["usa_bien_ia"]
    r = simular_sesion(
        persona, "EJ-001", session_id="t-a3-mudo", cv=DEMO_CV, llm=llm, models=MODELOS,
        politica=PoliticaLLM(persona, llm, "falso"), use_docker=False, use_ner=False,
    )
    assert r.metricas["respuestas_asistente_vacias"] == 1


def test_el_resumen_promedia_las_respuestas_vacias_de_a3_por_persona():
    from nomos.simulation.runner import ResultadoSesion

    rs = [ResultadoSesion("novato", 1, "EJ-001", f"s{i}", 0.5, None, 0.5, 0.5, 1,
                          metricas={"respuestas_asistente_vacias": v}) for i, v in enumerate((0, 3))]
    assert recuperacion(rs)["por_persona"]["novato"]["metricas"]["respuestas_asistente_vacias"] == 1.5
