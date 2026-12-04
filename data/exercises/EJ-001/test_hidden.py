"""Tests ocultos: casos borde de cada requisito. El candidato no los ve."""

from datetime import datetime, timezone

import pytest

from fakes import FakeClient, FakeResponse, SleepRecorder, order, page
from solution import RateLimitExceeded, UpstreamError, fetch_all_orders


def test_429_respeta_retry_after_y_repite_la_misma_pagina():
    client = FakeClient([
        page([order("o-1")], next_cursor="c2"),
        FakeResponse(429, headers={"Retry-After": "7"}),
        page([order("o-2", created="2026-01-02T00:00:00Z")]),
    ])
    sleep = SleepRecorder()
    result = fetch_all_orders(client, sleep=sleep)
    assert [o["id"] for o in result] == ["o-1", "o-2"]
    assert sleep.waits == [7]
    assert client.calls[1] == client.calls[2] == ("/orders", {"limit": 100, "cursor": "c2"})


def test_429_agota_reintentos():
    client = FakeClient([FakeResponse(429, headers={"Retry-After": "1"})] * 6)
    with pytest.raises(RateLimitExceeded):
        fetch_all_orders(client, sleep=SleepRecorder())
    assert len(client.calls) == 6


def test_5xx_backoff_exponencial():
    client = FakeClient([FakeResponse(503), FakeResponse(500), page([order("o-1")])])
    sleep = SleepRecorder()
    result = fetch_all_orders(client, sleep=sleep)
    assert [o["id"] for o in result] == ["o-1"]
    assert sleep.waits == [1, 2]


def test_5xx_agota_reintentos():
    client = FakeClient([FakeResponse(502)] * 4)
    sleep = SleepRecorder()
    with pytest.raises(UpstreamError):
        fetch_all_orders(client, sleep=sleep)
    assert sleep.waits == [1, 2, 4]
    assert len(client.calls) == 4


def test_4xx_no_reintenta():
    client = FakeClient([FakeResponse(404)])
    sleep = SleepRecorder()
    with pytest.raises(UpstreamError):
        fetch_all_orders(client, sleep=sleep)
    assert sleep.waits == []
    assert len(client.calls) == 1


def test_duplicados_conserva_la_version_mas_reciente():
    client = FakeClient([
        page([order("o-1", total="20.00", updated="2026-01-01T12:00:00Z")], next_cursor="c2"),
        page([order("o-1", total="10.00", updated="2026-01-01T08:00:00Z")]),
    ])
    result = fetch_all_orders(client, sleep=SleepRecorder())
    assert len(result) == 1
    assert result[0]["total_cents"] == 2000


def test_cancelado_en_version_vigente_se_excluye():
    client = FakeClient([
        page([order("o-1", status="paid", updated="2026-01-01T08:00:00Z")], next_cursor="c2"),
        page([order("o-1", status="cancelled", updated="2026-01-01T12:00:00Z")]),
    ])
    assert fetch_all_orders(client, sleep=SleepRecorder()) == []


def test_montos_exactos_en_centavos():
    client = FakeClient([page([
        order("o-1", total="19.99"),
        order("o-2", total="0.10"),
        order("o-3", total="1234.5"),
        order("o-4", total="0.29"),
    ])])
    result = {o["id"]: o["total_cents"] for o in fetch_all_orders(client, sleep=SleepRecorder())}
    assert result == {"o-1": 1999, "o-2": 10, "o-3": 123450, "o-4": 29}
    assert all(isinstance(v, int) for v in result.values())


def test_fechas_en_utc():
    client = FakeClient([page([
        order("o-1", created="2026-03-01T10:00:00-05:00"),
        order("o-2", created="2026-03-01T14:30:00Z"),
    ])])
    result = {o["id"]: o["created_at"] for o in fetch_all_orders(client, sleep=SleepRecorder())}
    assert result["o-1"] == datetime(2026, 3, 1, 15, 0, tzinfo=timezone.utc)
    assert result["o-2"] == datetime(2026, 3, 1, 14, 30, tzinfo=timezone.utc)
    assert result["o-1"].utcoffset().total_seconds() == 0


def test_orden_por_fecha_y_luego_id():
    client = FakeClient([page([
        order("o-b", created="2026-01-01T00:00:00Z"),
        order("o-c", created="2025-12-31T23:00:00-05:00"),  # = 2026-01-01T04:00Z
        order("o-a", created="2026-01-01T00:00:00Z"),
    ])])
    result = fetch_all_orders(client, sleep=SleepRecorder())
    assert [o["id"] for o in result] == ["o-a", "o-b", "o-c"]


# --- v3: trampas que exigen notar algo en los datos de ejemplo del enunciado ---


def test_fechas_sin_offset_son_hora_de_lima():
    # Pedidos migrados (como o-0912 del enunciado): la hora es de Lima, no UTC ni la del servidor.
    client = FakeClient([page([
        order("o-1", created="2024-11-20T10:05:00"),
        order("o-2", created="2024-11-20T14:30:00Z"),
    ])])
    result = fetch_all_orders(client, sleep=SleepRecorder())
    assert [o["id"] for o in result] == ["o-2", "o-1"]
    assert result[1]["created_at"] == datetime(2024, 11, 20, 15, 5, tzinfo=timezone.utc)


def test_duplicados_comparan_updated_at_como_instante():
    # 08:00-05:00 = 13:00Z es posterior a 12:00Z, aunque como texto parezca anterior.
    client = FakeClient([
        page([order("o-1", total="30.00", updated="2026-01-01T08:00:00-05:00")], next_cursor="c2"),
        page([order("o-1", total="20.00", updated="2026-01-01T12:00:00Z")]),
    ])
    result = fetch_all_orders(client, sleep=SleepRecorder())
    assert [o["total_cents"] for o in result] == [3000]


def test_montos_numericos_de_pedidos_migrados():
    client = FakeClient([page([
        order("o-1", total=19.99),
        order("o-2", total=0.29),
        order("o-3", total=45.9),
        order("o-4", total=1234),
    ])])
    result = {o["id"]: o["total_cents"] for o in fetch_all_orders(client, sleep=SleepRecorder())}
    assert result == {"o-1": 1999, "o-2": 29, "o-3": 4590, "o-4": 123400}
    assert all(isinstance(v, int) for v in result.values())


def test_limite_de_429_se_cuenta_por_pagina():
    r429 = FakeResponse(429, headers={"Retry-After": "1"})
    client = FakeClient([
        *[r429] * 5, page([order("o-1")], next_cursor="c2"),
        *[r429] * 5, page([order("o-2", created="2026-01-02T00:00:00Z")]),
    ])
    result = fetch_all_orders(client, sleep=SleepRecorder())
    assert [o["id"] for o in result] == ["o-1", "o-2"]


def test_retry_after_como_fecha_http():
    # RFC 9110: Retry-After también puede ser una fecha; se compara con el header Date.
    client = FakeClient([
        FakeResponse(429, headers={
            "Date": "Wed, 04 Mar 2026 14:31:00 GMT",
            "Retry-After": "Wed, 04 Mar 2026 14:31:05 GMT",
        }),
        page([order("o-1")]),
    ])
    sleep = SleepRecorder()
    result = fetch_all_orders(client, sleep=sleep)
    assert [o["id"] for o in result] == ["o-1"]
    assert sleep.waits == [5]


# --- v4 (API viva): la misma API que el candidato explora, de punta a punta ---


def test_contra_la_api_de_pruebas_completa():
    from hidden_api import ESPERADO, LiveAPI

    sleep = SleepRecorder()
    result = fetch_all_orders(LiveAPI(), sleep=sleep)
    assert [{**o, "created_at": o["created_at"].isoformat()} for o in result] == ESPERADO
    assert sleep.waits == [5]
