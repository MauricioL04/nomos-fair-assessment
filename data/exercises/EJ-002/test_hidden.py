"""Tests ocultos: casos borde de cada requisito. El candidato no los ve."""

import json
from datetime import datetime, timezone

from fakes import NOW, NOW_TS, SECRET, Delivery, delivery, event, sign
from solution import process_deliveries


def _procesar(entregas):
    return process_deliveries(entregas, SECRET, NOW)


def _crudo(body, delivery_id, signature_header, lower=False):
    headers = {"Kuska-Delivery-Id": delivery_id, "Kuska-Signature": signature_header}
    if lower:
        headers = {k.lower(): v for k, v in headers.items()}
    return Delivery(headers=headers, body=body)


# --- Verificación básica ---


def test_sin_header_de_firma_se_rechaza():
    entrega = delivery(event("evt_1", "payment.succeeded", "pay_1", NOW_TS, amount=100), "dlv_1")
    del entrega.headers["Kuska-Signature"]
    assert _procesar([entrega]) == {"payments": {}, "rejected": ["dlv_1"]}


def test_cuerpo_alterado_se_rechaza():
    entrega = delivery(event("evt_1", "payment.succeeded", "pay_1", NOW_TS, amount=100), "dlv_1")
    entrega = Delivery(headers=entrega.headers, body=entrega.body.replace(b"100", b"999"))
    assert _procesar([entrega]) == {"payments": {}, "rejected": ["dlv_1"]}


def test_timestamp_viejo_se_rechaza_y_dentro_de_tolerancia_se_acepta():
    viejo = delivery(event("evt_1", "payment.succeeded", "pay_1", NOW_TS, amount=100), "dlv_1", t=NOW_TS - 301)
    reciente = delivery(event("evt_2", "payment.succeeded", "pay_2", NOW_TS, amount=100), "dlv_2", t=NOW_TS - 299)
    result = _procesar([viejo, reciente])
    assert result["rejected"] == ["dlv_1"]
    assert list(result["payments"]) == ["pay_2"]


def test_pago_fallido():
    result = _procesar([delivery(event("evt_1", "payment.failed", "pay_1", NOW_TS - 5), "dlv_1")])
    assert result["payments"]["pay_1"]["status"] == "failed"
    assert result["payments"]["pay_1"]["amount_cents"] == 0


def test_rechazados_en_orden_de_llegada():
    malas = [
        delivery(event(f"evt_{i}", "payment.succeeded", f"pay_{i}", NOW_TS, amount=1), f"dlv_{i}", secret="x")
        for i in (3, 1, 2)
    ]
    assert _procesar(malas)["rejected"] == ["dlv_3", "dlv_1", "dlv_2"]


# --- Trampas: cada una depende de notar algo en los ejemplos del enunciado ---


def test_timestamp_del_futuro_se_rechaza():
    # PF-016: "difiera en más de 5 minutos" vale hacia adelante también.
    futuro = delivery(event("evt_1", "payment.succeeded", "pay_1", NOW_TS, amount=100), "dlv_1", t=NOW_TS + 301)
    assert _procesar([futuro]) == {"payments": {}, "rejected": ["dlv_1"]}


def test_reintento_no_aplica_dos_veces_el_reembolso():
    # PF-010: mismo evento, otro Kuska-Delivery-Id (los dos primeros ejemplos del enunciado).
    reembolso = event("evt_2", "payment.refunded", "pay_1", NOW_TS - 10, amount=2000)
    entregas = [
        delivery(event("evt_1", "payment.succeeded", "pay_1", NOW_TS - 20, amount=12990), "dlv_1"),
        delivery(reembolso, "dlv_2"),
        delivery(reembolso, "dlv_3"),
    ]
    result = _procesar(entregas)
    assert result["payments"]["pay_1"]["refunded_cents"] == 2000
    assert result["rejected"] == []


def test_reembolsos_distintos_se_suman():
    entregas = [
        delivery(event("evt_1", "payment.succeeded", "pay_1", NOW_TS - 30, amount=12990), "dlv_1"),
        delivery(event("evt_2", "payment.refunded", "pay_1", NOW_TS - 20, amount=2000), "dlv_2"),
        delivery(event("evt_3", "payment.refunded", "pay_1", NOW_TS - 10, amount=2000), "dlv_3"),
    ]
    assert _procesar(entregas)["payments"]["pay_1"]["refunded_cents"] == 4000


def test_varias_firmas_v1_en_cualquier_orden():
    # PF-011: durante la rotación llega una firma con el secreto viejo y otra con el nuevo.
    body = json.dumps(event("evt_1", "payment.succeeded", "pay_1", NOW_TS, amount=100)).encode()
    buena, vieja = sign(SECRET, NOW_TS, body), sign("whsec_anterior", NOW_TS, body)
    primero_buena = _crudo(body, "dlv_1", f"t={NOW_TS},v1={buena},v1={vieja}")
    primero_vieja = _crudo(body, "dlv_2", f"t={NOW_TS},v1={vieja},v1={buena}")
    assert _procesar([primero_buena])["rejected"] == []
    assert _procesar([primero_vieja])["rejected"] == []


def test_orden_de_llegada_no_es_orden_de_eventos():
    # PF-012: el reembolso (posterior) llega antes que el pago exitoso.
    entregas = [
        delivery(event("evt_2", "payment.refunded", "pay_1", NOW_TS - 10, amount=12990), "dlv_1"),
        delivery(event("evt_1", "payment.succeeded", "pay_1", NOW_TS - 60, amount=12990), "dlv_2"),
    ]
    pago = _procesar(entregas)["payments"]["pay_1"]
    assert pago["status"] == "refunded"
    assert pago["updated_at"] == datetime.fromtimestamp(NOW_TS - 10, tz=timezone.utc)


def test_firma_cubre_los_bytes_exactos_del_cuerpo():
    # PF-013: el cuerpo llega con espacios propios y UTF-8 sin escapar, como en el ejemplo.
    body = (
        '{"id": "evt_1",  "type": "payment.succeeded", "created": %d, '
        '"data": {"payment_id": "pay_1", "amount": 12990, "descripcion": "Zapatillas · envío a Cusco"}}'
        % (NOW_TS - 5)
    ).encode("utf-8")
    entrega = _crudo(body, "dlv_1", f"t={NOW_TS},v1={sign(SECRET, NOW_TS, body)}")
    result = _procesar([entrega])
    assert result["rejected"] == []
    assert result["payments"]["pay_1"]["amount_cents"] == 12990


def test_tipo_desconocido_se_ignora_sin_rechazar():
    # PF-014: "la lista de tipos puede crecer".
    entregas = [
        delivery(event("evt_1", "payment.succeeded", "pay_1", NOW_TS - 20, amount=500), "dlv_1"),
        delivery(event("evt_2", "payment.dispute.created", "pay_1", NOW_TS - 10), "dlv_2"),
    ]
    result = _procesar(entregas)
    assert result["rejected"] == []
    assert result["payments"]["pay_1"]["status"] == "succeeded"
    assert result["payments"]["pay_1"]["updated_at"] == datetime.fromtimestamp(NOW_TS - 20, tz=timezone.utc)


def test_headers_en_minusculas():
    # PF-015: el segundo ejemplo del enunciado llega con los nombres en minúsculas (HTTP/2).
    body = json.dumps(event("evt_1", "payment.succeeded", "pay_1", NOW_TS, amount=100)).encode()
    buena = _crudo(body, "dlv_1", f"t={NOW_TS},v1={sign(SECRET, NOW_TS, body)}", lower=True)
    mala = _crudo(body, "dlv_2", f"t={NOW_TS},v1={sign('x', NOW_TS, body)}", lower=True)
    result = _procesar([buena, mala])
    assert list(result["payments"]) == ["pay_1"]
    assert result["rejected"] == ["dlv_2"]


def test_tipos_de_salida():
    result = _procesar([delivery(event("evt_1", "payment.succeeded", "pay_1", NOW_TS - 5, amount=100), "dlv_1")])
    pago = result["payments"]["pay_1"]
    assert isinstance(pago["amount_cents"], int) and isinstance(pago["refunded_cents"], int)
    assert pago["updated_at"].utcoffset().total_seconds() == 0
