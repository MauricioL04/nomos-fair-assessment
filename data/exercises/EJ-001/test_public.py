"""Tests visibles para el candidato."""

from fakes import FakeClient, SleepRecorder, order, page
from solution import fetch_all_orders


def test_recorre_todas_las_paginas():
    client = FakeClient([
        page([order("o-1")], next_cursor="c2"),
        page([order("o-2", created="2026-01-02T00:00:00Z")]),
    ])
    result = fetch_all_orders(client, sleep=SleepRecorder())
    assert [o["id"] for o in result] == ["o-1", "o-2"]
    assert client.calls == [
        ("/orders", {"limit": 100}),
        ("/orders", {"limit": 100, "cursor": "c2"}),
    ]


def test_excluye_cancelados():
    client = FakeClient([page([order("o-1"), order("o-2", status="cancelled")])])
    result = fetch_all_orders(client, sleep=SleepRecorder())
    assert [o["id"] for o in result] == ["o-1"]
