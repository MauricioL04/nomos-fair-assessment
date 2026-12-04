"""Tests visibles para el candidato."""

from datetime import datetime, timezone

from fakes import NOW, NOW_TS, SECRET, delivery, event
from solution import process_deliveries


def test_pago_exitoso():
    evt = event("evt_1", "payment.succeeded", "pay_1", created=NOW_TS - 10, amount=12990)
    result = process_deliveries([delivery(evt, "dlv_1")], SECRET, NOW)
    assert result == {
        "payments": {
            "pay_1": {
                "status": "succeeded",
                "amount_cents": 12990,
                "refunded_cents": 0,
                "updated_at": datetime(2026, 3, 4, 14, 30, 50, tzinfo=timezone.utc),
            }
        },
        "rejected": [],
    }


def test_firma_con_otro_secreto_se_rechaza():
    evt = event("evt_1", "payment.succeeded", "pay_1", created=NOW_TS - 10, amount=12990)
    result = process_deliveries([delivery(evt, "dlv_1", secret="whsec_otro")], SECRET, NOW)
    assert result == {"payments": {}, "rejected": ["dlv_1"]}


def test_reembolso():
    entregas = [
        delivery(event("evt_1", "payment.succeeded", "pay_1", NOW_TS - 20, amount=12990), "dlv_1"),
        delivery(event("evt_2", "payment.refunded", "pay_1", NOW_TS - 10, amount=2000), "dlv_2"),
    ]
    pago = process_deliveries(entregas, SECRET, NOW)["payments"]["pay_1"]
    assert pago["status"] == "refunded"
    assert pago["amount_cents"] == 12990
    assert pago["refunded_cents"] == 2000
