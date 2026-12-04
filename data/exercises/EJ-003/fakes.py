"""Cliente falso de la API de cambios del catálogo, compartido por los tests públicos y ocultos."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class FakeResponse:
    status_code: int
    body: dict | None = None
    headers: dict = field(default_factory=dict)

    def json(self):
        return self.body


class FakeClient:
    """Devuelve las respuestas en el orden dado y registra cada petición."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    def get(self, path, params=None):
        self.calls.append((path, dict(params or {})))
        if not self._responses:
            raise AssertionError("Se hicieron más peticiones de las esperadas")
        return self._responses.pop(0)


def product(sku, name="Producto", price="10.00", stock=5, version=1):
    return {"sku": sku, "name": name, "price": price, "stock": stock, "version": version}


def page(changes, next_since="t-0100", has_more=False):
    return FakeResponse(200, {"changes": changes, "next_since": next_since, "has_more": has_more})


def item(sku, name="Producto", price_cents=1000, stock=5, version=1):
    """Un producto tal como lo guarda el catálogo (la salida de sync_catalog)."""
    return {"sku": sku, "name": name, "price_cents": price_cents, "stock": stock, "version": version}
