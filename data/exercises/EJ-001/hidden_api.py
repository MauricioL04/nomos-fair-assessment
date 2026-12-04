"""API de pruebas de Andes Retail (modo "API viva"). NUNCA se muestra al candidato ni al prompt.

El candidato la explora ejecutándola (`python -m nomos.exercises.explorar EJ-001 ...`) y así
descubre lo que la documentación no cuenta. Cada comportamiento que evalúa un test oculto se
puede observar aquí de forma determinista:

- página 1: `o-0912`, un pedido migrado, con `total` como número JSON y fechas sin offset;
- la primera petición de la página 2 responde `429` con `Retry-After` como fecha HTTP y `Date`;
- página 2: `o-0912` reprocesado con la misma hora de pared y offset `-05:00` (revela que las
  fechas sin offset son hora de Lima); `o-4480` reprocesado con un `updated_at` que como texto
  parece posterior pero es anterior; `o-4472` reprocesado como cancelado.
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
        "data": [
            {"id": "o-4471", "total": "129.90", "status": "paid",
             "created_at": "2026-03-04T09:12:00-05:00", "updated_at": "2026-03-04T09:15:32-05:00"},
            {"id": "o-0912", "total": 45.9, "status": "shipped",
             "created_at": "2024-11-20T10:05:00", "updated_at": "2024-11-20T10:05:00"},
            {"id": "o-4472", "total": "8.5", "status": "pending",
             "created_at": "2026-03-04T14:31:00Z", "updated_at": "2026-03-04T14:31:00Z"},
            {"id": "o-4480", "total": "19.99", "status": "paid",
             "created_at": "2026-03-05T08:00:00-05:00", "updated_at": "2026-03-05T08:00:00-05:00"},
        ],
        "next_cursor": "c2",
    },
    "c2": {
        "data": [
            {"id": "o-0912", "total": "45.90", "status": "shipped",
             "created_at": "2024-11-20T10:05:00-05:00", "updated_at": "2024-11-21T09:00:00-05:00"},
            # 12:30Z es ANTERIOR a 08:00-05:00 (= 13:00Z): la versión vigente es la de la página 1.
            {"id": "o-4480", "total": "25.00", "status": "paid",
             "created_at": "2026-03-05T08:00:00-05:00", "updated_at": "2026-03-05T12:30:00Z"},
            {"id": "o-4472", "total": "8.5", "status": "cancelled",
             "created_at": "2026-03-04T14:31:00Z", "updated_at": "2026-03-04T15:00:00Z"},
        ],
        "next_cursor": "c3",
    },
    "c3": {
        "data": [
            {"id": "o-4495", "total": "0.29", "status": "paid",
             "created_at": "2026-03-06T10:00:00Z", "updated_at": "2026-03-06T10:00:00Z"},
        ],
        "next_cursor": None,
    },
}

RATE_LIMIT_HEADERS = {
    "Date": "Wed, 04 Mar 2026 14:31:00 GMT",
    "Retry-After": "Wed, 04 Mar 2026 14:31:05 GMT",
}


class LiveAPI:
    """Cliente con la misma interfaz que el de la documentación: `get(path, params)`."""

    def __init__(self):
        self.calls = []
        self._rate_limited = set()

    def get(self, path, params=None):
        params = dict(params or {})
        self.calls.append((path, params))
        if path != "/orders":
            return LiveResponse(404, {"error": "not_found"})
        cursor = params.get("cursor")
        if cursor not in PAGINAS or params.get("limit") not in (None, 100):
            return LiveResponse(400, {"error": "invalid_params"})
        if cursor == "c2" and cursor not in self._rate_limited:
            self._rate_limited.add(cursor)
            return LiveResponse(429, {"error": "rate_limited"}, dict(RATE_LIMIT_HEADERS))
        return LiveResponse(200, PAGINAS[cursor])


# Lo que debe devolver una solución correcta contra esta API (fechas en UTC, ISO 8601).
ESPERADO = [
    {"id": "o-0912", "status": "shipped", "total_cents": 4590, "created_at": "2024-11-20T15:05:00+00:00"},
    {"id": "o-4471", "status": "paid", "total_cents": 12990, "created_at": "2026-03-04T14:12:00+00:00"},
    {"id": "o-4480", "status": "paid", "total_cents": 1999, "created_at": "2026-03-05T13:00:00+00:00"},
    {"id": "o-4495", "status": "paid", "total_cents": 29, "created_at": "2026-03-06T10:00:00+00:00"},
]
