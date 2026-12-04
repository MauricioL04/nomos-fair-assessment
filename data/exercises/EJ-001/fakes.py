"""Cliente falso de la API de pedidos, compartido por los tests públicos y ocultos."""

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


class SleepRecorder:
    def __init__(self):
        self.waits = []

    def __call__(self, seconds):
        self.waits.append(seconds)


def order(id, total="10.00", status="paid", created="2026-01-01T00:00:00Z", updated=None):
    return {
        "id": id,
        "total": total,
        "status": status,
        "created_at": created,
        "updated_at": updated or created,
    }


def page(orders, next_cursor=None):
    return FakeResponse(200, {"data": orders, "next_cursor": next_cursor})
