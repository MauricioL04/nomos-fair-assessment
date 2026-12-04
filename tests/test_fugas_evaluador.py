"""Fugas de identidad hacia el evaluador humano (revisión del 31/10): una función con el apellido
del candidato llegaba al `motivo` de A4, al id de la pregunta de autoría y al informe de
integridad; las respuestas con su nombre o su correo, al registro de `runs/sessions`. Nada de la
bóveda (nombre, apellidos, universidad, contacto) debe salir hacia el evaluador."""

import json

from nomos.explicacion import explicar
from nomos.orchestrator.demo import DEMO_CV, FakeLLM
from nomos.orchestrator.live import LiveSession

MODELOS = dict.fromkeys(("anonymizer", "assistant", "judge"), "falso")
FUGAS = ("Quispe", "quispe", "Mamani", "mamani", "maria.quispe@correo.example", "987 654 321",
         "Universidad Nacional de Ingeniería", "San Juan de Lurigancho")
FUNCION = '''

def reporte_quispe_mamani(pedidos):
    """Resumen propio."""
    total = 0
    for pedido in pedidos:
        if pedido:
            total += 1
    contacto = "987 654 321"
    return total, contacto
'''


def test_identidad_no_llega_al_evaluador_ni_al_registro(tmp_path):
    s = LiveSession("t-fuga", llm=FakeLLM(), models=MODELOS, use_docker=False, use_ner=False,
                    runs_dir=tmp_path)
    _, inicial = s.start(DEMO_CV)
    s.save_code(inicial + FUNCION)
    pregunta = s.submit()
    while pregunta is not None:
        pregunta = s.answer("Soy María Quispe Mamani, escríbanme a maria.quispe@correo.example o al "
                            "987 654 321; estudié en la Universidad Nacional de Ingeniería.")
    # Precondición: la fuga existe en el estado operativo (el motivo cita la función).
    assert any("quispe" in (t.motivo or "") for t in s.state.transcript)
    s.close()

    vista = json.dumps(s.audit_summary(), ensure_ascii=False)
    registro = (tmp_path / "sessions" / "t-fuga.json").read_text(encoding="utf-8")
    md = explicar(s.audit_summary())
    for dato in FUGAS:
        assert dato not in vista, f"evaluador: {dato}"
        assert dato not in registro, f"runs/sessions: {dato}"
        assert dato not in md, f"explicación: {dato}"
    # La bóveda sí lo conserva (es su función) y va aparte.
    assert "Quispe" in (tmp_path / "vault" / "t-fuga.json").read_text(encoding="utf-8")


def test_dni_sin_prefijo_no_llega_al_evaluador_ni_al_registro(tmp_path):
    # F3-API-04: un número de 8 dígitos sin «DNI» delante pasaba entero al evaluador.
    s = LiveSession("t-dni", llm=FakeLLM(), models=MODELOS, use_docker=False, use_ner=False,
                    runs_dir=tmp_path)
    _, inicial = s.start(DEMO_CV)
    s.save_code(inicial + "\n# Autora: 45678912\n")
    pregunta = s.submit()
    while pregunta is not None:
        pregunta = s.answer("Sigo el cursor 45678912; el lote vence el 20261119.")
    s.close()
    vista = json.dumps(s.audit_summary(), ensure_ascii=False)
    registro = (tmp_path / "sessions" / "t-dni.json").read_text(encoding="utf-8")
    md = explicar(s.audit_summary())
    for nombre, texto in (("evaluador", vista), ("runs/sessions", registro), ("explicación", md)):
        assert "45678912" not in texto, nombre
    for nombre, texto in (("evaluador", vista), ("runs/sessions", registro)):
        assert "20261119" in texto, f"{nombre}: una fecha AAAAMMDD no es un DNI"
        assert "[DNI]" in texto, nombre


def test_dni_suelto_respeta_montos_fechas_e_identificadores():
    from nomos.debias.detect import tapar_dni_suelto

    assert tapar_dni_suelto("mi número es 45678912.") == "mi número es [DNI]."
    assert tapar_dni_suelto("(07654321)") == "([DNI])"
    assert tapar_dni_suelto("documento:45678912") == "documento:[DNI]"
    assert tapar_dni_suelto("nro: 45678912, ok") == "nro: [DNI], ok"
    assert tapar_dni_suelto('{"dni":45678912}') == '{"dni":[DNI]}'
    for texto in ("S/ 12345678.50", "12345678,50 soles", "$12345678", "timeout = 10000000",
                  "fecha 20261119", "ts 1731999999", "ms 1731999999123", "id 12345678-aaaa-bbbb",
                  "x_12345678", "abc12345678", "v1.12345678", "10_000_000", "hora 12:34:56",
                  "123456789", "1234567"):
        assert tapar_dni_suelto(texto) == texto, texto
