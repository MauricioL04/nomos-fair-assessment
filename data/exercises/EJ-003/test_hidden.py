"""Tests ocultos: casos borde de cada requisito. El candidato no los ve."""

import pytest

from fakes import FakeClient, FakeResponse, item, page, product
from solution import SyncError, sync_catalog

# --- Lo que dice la documentación ---


def test_tipos_de_salida_y_montos_exactos():
    client = FakeClient([page([
        product("YK-1", price="4.2", stock=3),
        product("YK-2", price="0.29"),
        product("YK-3", price="1234.5"),
    ], next_since="t-0001")])
    catalog, since = sync_catalog(client, {}, None)
    assert {s: p["price_cents"] for s, p in catalog.items()} == {"YK-1": 420, "YK-2": 29, "YK-3": 123450}
    assert all(isinstance(p["price_cents"], int) for p in catalog.values())
    assert catalog["YK-1"] == item("YK-1", price_cents=420, stock=3)
    assert isinstance(since, str)


def test_guarda_el_token_de_la_ultima_pagina():
    client = FakeClient([
        page([product("YK-1")], next_since="t-0002", has_more=True),
        page([product("YK-2")], next_since="t-0003", has_more=True),
        page([product("YK-3")], next_since="t-0004"),
    ])
    catalog, since = sync_catalog(client, {}, "t-0001")
    assert set(catalog) == {"YK-1", "YK-2", "YK-3"}
    assert since == "t-0004"
    assert [c[1].get("since") for c in client.calls] == ["t-0001", "t-0002", "t-0003"]


def test_conserva_los_productos_que_no_cambiaron():
    previo = {"YK-1": item("YK-1"), "YK-2": item("YK-2", stock=None)}
    client = FakeClient([page([product("YK-3")], next_since="t-0010")])
    catalog, _ = sync_catalog(client, previo, "t-0009")
    assert catalog["YK-1"] == item("YK-1") and catalog["YK-2"] == item("YK-2", stock=None)
    assert "YK-3" in catalog


@pytest.mark.parametrize("status", [400, 503])
def test_otros_errores_lanzan_sync_error(status):
    client = FakeClient([FakeResponse(status, {"error": "x"})])
    with pytest.raises(SyncError):
        sync_catalog(client, {}, "t-0001")


def test_token_vencido_resincroniza_todo_y_descarta_el_catalogo_viejo():
    # PF-022 (escrito en el enunciado): tras un 410 el catálogo anterior no es confiable.
    previo = {"YK-1": item("YK-1"), "YK-OLD": item("YK-OLD")}
    client = FakeClient([
        FakeResponse(410, {"error": "since_expired"}),
        page([product("YK-1", price="11.00", version=5)], next_since="t-0200"),
    ])
    catalog, since = sync_catalog(client, previo, "t-0001")
    assert catalog == {"YK-1": item("YK-1", price_cents=1100, version=5)}
    assert since == "t-0200"
    assert client.calls[1] == ("/products/changes", {"limit": 50})


# --- Lo que solo se descubre explorando la API de pruebas ---


def test_baja_de_un_producto():
    # PF-017: una baja solo trae sku, deleted y version.
    previo = {"YK-1": item("YK-1"), "YK-2": item("YK-2")}
    client = FakeClient([page([{"sku": "YK-1", "deleted": True, "version": 2}])])
    catalog, _ = sync_catalog(client, previo, "t-0001")
    assert set(catalog) == {"YK-2"}


def test_baja_de_un_producto_que_nunca_estuvo():
    # PF-021
    client = FakeClient([page([{"sku": "YK-9", "deleted": True, "version": 1}, product("YK-1")])])
    catalog, _ = sync_catalog(client, {}, None)
    assert set(catalog) == {"YK-1"}


def test_precio_como_objeto():
    # PF-018
    client = FakeClient([page([
        product("YK-1", price={"amount": "9.50", "currency": "PEN"}),
        product("YK-2", price={"amount": "0.29", "currency": "PEN"}),
    ])])
    catalog, _ = sync_catalog(client, {}, None)
    assert catalog["YK-1"]["price_cents"] == 950 and catalog["YK-2"]["price_cents"] == 29


def test_stock_nulo_y_stock_como_texto():
    # PF-019: null es "sin control de stock", no 0; el texto se convierte a int.
    client = FakeClient([page([product("YK-1", stock=None), product("YK-2", stock="15"), product("YK-3", stock=0)])])
    catalog, _ = sync_catalog(client, {}, None)
    assert catalog["YK-1"]["stock"] is None
    assert catalog["YK-2"]["stock"] == 15 and isinstance(catalog["YK-2"]["stock"], int)
    assert catalog["YK-3"]["stock"] == 0


def test_un_cambio_viejo_que_llega_tarde_no_pisa_al_nuevo():
    # PF-020: manda la versión, no el orden de llegada.
    client = FakeClient([
        page([product("YK-1", price="3.10", version=4)], next_since="t-2", has_more=True),
        page([product("YK-1", price="2.80", version=2)]),
    ])
    catalog, _ = sync_catalog(client, {}, None)
    assert catalog["YK-1"]["price_cents"] == 310 and catalog["YK-1"]["version"] == 4


def test_un_cambio_viejo_no_pisa_al_catalogo_existente():
    previo = {"YK-1": item("YK-1", price_cents=900, version=7)}
    client = FakeClient([page([product("YK-1", price="1.00", version=6)])])
    catalog, _ = sync_catalog(client, previo, "t-0001")
    assert catalog["YK-1"] == item("YK-1", price_cents=900, version=7)


def test_pagina_vacia_con_has_more_sigue_pidiendo():
    # PF-023
    client = FakeClient([
        page([product("YK-1")], next_since="t-2", has_more=True),
        page([], next_since="t-3", has_more=True),
        page([product("YK-2")], next_since="t-4"),
    ])
    catalog, since = sync_catalog(client, {}, None)
    assert set(catalog) == {"YK-1", "YK-2"} and since == "t-4"


# --- API viva: la misma API que el candidato explora, de punta a punta ---


def test_contra_la_api_de_pruebas_completa():
    from hidden_api import ESPERADO, LiveAPI

    assert sync_catalog(LiveAPI(), {}, None) == ESPERADO


def test_contra_la_api_de_pruebas_con_un_token_vencido():
    from hidden_api import ESPERADO, LiveAPI

    viejo = {"YK-OLD": item("YK-OLD")}
    assert sync_catalog(LiveAPI(), viejo, "t-0001") == ESPERADO
