"""API de pruebas de Yaku Distribuciones (modo "API viva"). NUNCA se muestra al candidato ni al prompt.

El candidato la explora ejecutándola (`python -m nomos.exercises.explorar EJ-003 ...`) y así
descubre lo que la documentación no cuenta. Cada comportamiento que evalúa un test oculto se
puede observar aquí de forma determinista:

- página 1 (sin `since`): `YK-101` trae el precio como objeto `{amount, currency}` y el stock
  como texto; `YK-102` trae `stock: null`; `YK-103` llega con la versión 4;
- página 2 (`since=t-0104`): vacía, pero con `has_more: true`;
- página 3 (`since=t-0104b`): `YK-103` reaparece con la versión 2 (un cambio viejo que llegó
  tarde); `YK-102` se da de baja con un cambio que solo trae `sku`, `deleted` y `version`;
  `YK-900`, que nunca apareció, también se da de baja;
- un `since` que la API no reconoce (vencido) responde `410`.
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class LiveResponse:
    status_code: int
    body: dict | None = None
    headers: dict = field(default_factory=dict)

    def json(self):
        return self.body


PAGINAS = {
    None: {
        "changes": [
            {"sku": "YK-100", "name": "Arroz extra 5 kg", "price": "24.90", "stock": 40, "version": 1},
            {"sku": "YK-101", "name": "Aceite vegetal 1 L", "price": {"amount": "9.50", "currency": "PEN"},
             "stock": "15", "version": 1},
            {"sku": "YK-102", "name": "Azúcar rubia 1 kg", "price": "4.2", "stock": None, "version": 1},
            {"sku": "YK-103", "name": "Fideos tallarín 500 g", "price": "3.10", "stock": 60, "version": 4},
        ],
        "next_since": "t-0104",
        "has_more": True,
    },
    "t-0104": {"changes": [], "next_since": "t-0104b", "has_more": True},
    "t-0104b": {
        "changes": [
            # La versión 2 es más vieja que la 4 que ya llegó: no debe pisarla.
            {"sku": "YK-103", "name": "Fideos tallarín 500 g", "price": "2.80", "stock": 55, "version": 2},
            {"sku": "YK-102", "deleted": True, "version": 2},
            {"sku": "YK-900", "deleted": True, "version": 1},
            {"sku": "YK-104", "name": "Leche evaporada 400 g", "price": {"amount": "3.60", "currency": "PEN"},
             "stock": 120, "version": 1},
            {"sku": "YK-105", "name": "Bolsa ecológica", "price": "0.50", "stock": None, "version": 1},
        ],
        "next_since": "t-0131",
        "has_more": False,
    },
    "t-0131": {"changes": [], "next_since": "t-0131", "has_more": False},
}


class LiveAPI:
    """Cliente con la misma interfaz que el de la documentación: `get(path, params)`."""

    def __init__(self):
        self.calls = []

    def get(self, path, params=None):
        params = dict(params or {})
        self.calls.append((path, params))
        if path != "/products/changes":
            return LiveResponse(404, {"error": "not_found"})
        if params.get("limit") not in (None, 50):
            return LiveResponse(400, {"error": "invalid_params"})
        since = params.get("since")
        if since not in PAGINAS:
            return LiveResponse(410, {"error": "since_expired"})
        return LiveResponse(200, PAGINAS[since])


# Lo que debe devolver una solución correcta al sincronizar desde cero contra esta API.
ESPERADO = (
    {
        "YK-100": {"sku": "YK-100", "name": "Arroz extra 5 kg", "price_cents": 2490, "stock": 40, "version": 1},
        "YK-101": {"sku": "YK-101", "name": "Aceite vegetal 1 L", "price_cents": 950, "stock": 15, "version": 1},
        "YK-103": {"sku": "YK-103", "name": "Fideos tallarín 500 g", "price_cents": 310, "stock": 60, "version": 4},
        "YK-104": {"sku": "YK-104", "name": "Leche evaporada 400 g", "price_cents": 360, "stock": 120, "version": 1},
        "YK-105": {"sku": "YK-105", "name": "Bolsa ecológica", "price_cents": 50, "stock": None, "version": 1},
    },
    "t-0131",
)
