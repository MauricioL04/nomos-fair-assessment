"""Regresiones v6, tercera vuelta; NER local y respuestas prefijadas, sin red ni LLM."""

import json

import pytest

from nomos.explicacion import explicar


def test_b1_historial_de_dos_turnos_con_ner_real_conserva_codigo_compilable():
    from nomos.agents.assistant import respond
    from nomos.debias.detect import ner_available
    from nomos.orchestrator.demo import FakeLLM

    assert ner_available(), "Esta regresión requiere el NER instalado, no un reemplazo"
    codigo = 'from datetime import timedelta\nespera = timedelta(seconds=1)\n'
    sugerencia = f'Prueba esto, María Quispe:\n```python\n{codigo}```'

    class AsistenteConCodigo(FakeLLM):
        def chat(self, **kwargs):
            super().chat(**kwargs)
            return sugerencia

    llm = AsistenteConCodigo()
    vista = {"session_id": "b1-historial", "exercise_id": "EJ-001",
             "artifact": {"final_code": "", "events": []}}
    eventos = respond(vista, "¿Cómo espero un segundo?", llm=llm, model="falso",
                      conocidos=["María", "Quispe"], use_ner=True)
    vista["artifact"]["events"] = [e.model_dump(mode="json") for e in eventos]
    respond(vista, "¿Puedes explicar la espera?", llm=llm, model="falso",
            conocidos=["María", "Quispe"], use_ner=True)

    assert len(llm.calls) == 2
    mensajes = llm.calls[1]["messages"]
    assert [m["role"] for m in mensajes] == ["system", "user", "assistant", "user"]
    historial = mensajes[2]["content"]
    recibido = historial.split('```python\n', 1)[1].split('```', 1)[0]
    compile(recibido, '<historial-a3>', 'exec')
    assert recibido == codigo
    assert 'María' not in historial and 'Quispe' not in historial
    assert '[CANDIDATO]' in historial


def test_c2_auditoria_tapa_identidad_en_id_y_r5_sin_cambiar_la_regla():
    from nomos.orchestrator.demo import DEMO_CV, FakeLLM
    from nomos.orchestrator.live import LiveSession
    from nomos.orchestrator.state import Turn

    sesion = LiveSession("c2-auditoria", llm=FakeLLM(), models={"anonymizer": "falso"},
                         runs_dir=None, use_ner=False, use_docker=False)
    sesion.start(DEMO_CV)
    sesion.state.artifact.final_code = (
        'def solucion_de_maria_quispe():\n    cantidad = 1\n    return cantidad\n')
    qid = 'integridad:solucion_de_maria_quispe:1'
    sesion.state.transcript = [
        Turn(speaker='interviewer', question_node_id=qid, text='¿Qué hace esa función?'),
        Turn(speaker='candidate', text='No sé'),
    ]
    original = sesion.informe_integridad()
    [r5] = [a for a in original['alertas'] if a['regla'] == 'R5_explicacion_incoherente']
    assert r5['evidencia']['bloque'] == 'solucion_de_maria_quispe'
    assert {'maria', 'quispe'} <= set(r5['evidencia']['rasgos'])

    auditoria = sesion.audit_summary()
    texto = json.dumps(auditoria, ensure_ascii=False).lower()
    assert 'maria' not in texto and 'maría' not in texto and 'quispe' not in texto
    assert auditoria['transcripcion'][0]['question_node_id'] == (
        'integridad:solucion_de_[CANDIDATO]_[CANDIDATO]:1')
    [r5_audit] = [a for a in auditoria['integridad']['alertas']
                  if a['regla'] == 'R5_explicacion_incoherente']
    assert r5_audit['evidencia']['bloque'] == 'solucion_de_[CANDIDATO]_[CANDIDATO]'
    assert r5_audit['evidencia']['rasgos'].count('[CANDIDATO]') == 2
    assert r5_audit['evidencia']['lineas'] == r5['evidencia']['lineas']
    assert r5_audit['evidencia']['turno'] == r5['evidencia']['turno']
    assert auditoria['integridad']['contexto'] == original['contexto']
    assert auditoria['integridad']['revision_humana'] is True
    assert sesion.informe_integridad() == original
    assert sesion.state.transcript[0].question_node_id == qid


@pytest.mark.parametrize('motivo', ['pytest terminó con código 137', None])
def test_c3_explicacion_muestra_motivo_de_ejecucion_invalida(motivo):
    registro = {'session_id': 'c3', 'puntaje_final': 0,
                'senales': {'s1': 0, 's2': 0, 's3': 0,
                            's1_desglose': {'tasa_tests': 0, 'ejecucion_invalida': motivo}}}
    texto = explicar(registro)
    if motivo:
        assert f'Ejecución inválida: {motivo}' in texto
    else:
        assert 'Ejecución inválida' not in texto
