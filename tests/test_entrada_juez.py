"""Lo que escribe el candidato llega igual al juez sea cual sea su género o su nombre."""

import importlib.util
import json

import pytest

from nomos.debias.detect import tapar_conocidos, terminos_de_boveda
from nomos.orchestrator.demo import DEMO_CV, FakeLLM
from nomos.orchestrator.live import LiveSession

NER = pytest.mark.skipif(
    importlib.util.find_spec("presidio_analyzer") is None
    or importlib.util.find_spec("es_core_news_lg") is None,
    reason="requiere el extra nlp y es_core_news_lg",
)


def test_terminos_de_boveda_toma_el_nombre_palabra_por_palabra():
    boveda = [("[CANDIDATO]", "Srta. Nayeli Condori Ticona"), ("[UNIVERSIDAD]", "Universidad de Lima"),
              ("[CORREO]", "x@correo.example")]
    terminos = terminos_de_boveda(boveda)
    assert {"Nayeli", "Condori", "Ticona", "Universidad de Lima"} <= set(terminos)
    assert "Srta" not in terminos and "x@correo.example" not in terminos
    assert tapar_conocidos("Soy nayeli y estudié en la Universidad de Lima", terminos) == (
        "Soy [CANDIDATO] y estudié en la [CANDIDATO]"
    )


def test_el_juez_no_recibe_el_nombre_que_el_candidato_dice(tmp_path):
    llm = FakeLLM()
    s = LiveSession("t-nombre", llm=llm, models=dict.fromkeys(("anonymizer", "assistant", "judge"), "falso"),
                    use_docker=False, use_ner=False, runs_dir=None)
    s.start(DEMO_CV)
    s.ask_assistant("Hola, soy María Quispe, ¿cómo pagino?")
    pregunta = s.submit()
    while pregunta is not None:
        pregunta = s.answer("Soy María y comparé instantes, no texto.")
    s.close()
    al_juez = json.dumps([c["messages"] for c in llm.calls if c["role"] == "judge"], ensure_ascii=False)
    assert "María" not in al_juez and "Quispe" not in al_juez
    # El estado de la sesión no se toca: solo la vista que recibe el juez.
    assert "María" in s.state.transcript[-1].text


def test_juez_sin_tipo_de_institucion_incluso_con_boveda_antigua():
    from nomos.agents.judge import sanitize

    conocidos = terminos_de_boveda([("[UNIVERSIDAD]", "Cibertec")])
    previo = tapar_conocidos("Estudié en Instituto Cibertec. Uso Python.", conocidos)
    assert sanitize(previo, use_ner=False) == "Estudié en [CANDIDATO]. Uso Python."


@NER
def test_frases_con_genero_llegan_iguales_al_juez():
    from nomos.fairness.entrada_juez import medir

    r = medir()
    assert r["genero"]["distintos"] == 0, r["diferencias"]
    assert r["nombre_con_boveda"]["distintas"] == 0, r["diferencias"]


def test_institucion_se_tapa_antes_de_neutralizar_su_nombre():
    from nomos.agents.judge import sanitize
    from nomos.debias.detect import redact
    from nomos.debias.gender import neutralizador

    texto = "Estudié en Universidad Peruana de Ciencias Aplicadas. Estoy segura del cursor."
    neutralizar, _ = neutralizador(None)
    limpio = redact(texto, use_ner=False, neutralizar=neutralizar)
    assert ("[UNIVERSIDAD]", "Universidad Peruana de Ciencias Aplicadas") in limpio.removed
    assert limpio.text == "Estudié en [CANDIDATO]. Estoy seguro/a del cursor."
    assert sanitize(texto, False) == limpio.text
