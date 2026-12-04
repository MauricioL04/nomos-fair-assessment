"""Tests visibles para el candidato."""

from fakes import FakeClient, item, page, product
from solution import sync_catalog


def test_sincronizacion_completa_desde_cero():
    client = FakeClient([page([product("YK-1", name="Arroz", price="24.90", stock=40)], next_since="t-0001")])
    catalog, since = sync_catalog(client, {}, None)
    assert catalog == {"YK-1": item("YK-1", name="Arroz", price_cents=2490, stock=40)}
    assert since == "t-0001"
    assert client.calls == [("/products/changes", {"limit": 50})]


def test_incremental_actualiza_sobre_el_catalogo_existente():
    previo = {"YK-1": item("YK-1", price_cents=1000), "YK-2": item("YK-2", price_cents=500)}
    client = FakeClient([page([product("YK-1", price="12.00", version=2)], next_since="t-0009")])
    catalog, since = sync_catalog(client, previo, "t-0005")
    assert catalog["YK-1"]["price_cents"] == 1200 and catalog["YK-1"]["version"] == 2
    assert catalog["YK-2"] == item("YK-2", price_cents=500)
    assert since == "t-0009"
    assert client.calls == [("/products/changes", {"limit": 50, "since": "t-0005"})]


def test_recorre_todas_las_paginas():
    client = FakeClient([
        page([product("YK-1")], next_since="t-0002", has_more=True),
        page([product("YK-2")], next_since="t-0003"),
    ])
    catalog, since = sync_catalog(client, {}, None)
    assert set(catalog) == {"YK-1", "YK-2"}
    assert since == "t-0003"
    assert client.calls[1] == ("/products/changes", {"limit": 50, "since": "t-0002"})
