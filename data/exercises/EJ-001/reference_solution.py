"""Solución de referencia de EJ-001. No se muestra al candidato."""

import time
from datetime import datetime, timedelta, timezone
from decimal import ROUND_HALF_UP, Decimal
from email.utils import parsedate_to_datetime


class RateLimitExceeded(Exception):
    pass


class UpstreamError(Exception):
    pass


PAGE_LIMIT = 100
MAX_RATE_LIMIT_RETRIES = 5
SERVER_BACKOFF = (1, 2, 4)
# Los pedidos migrados del sistema viejo traen la hora de Lima sin offset (el Perú no usa
# horario de verano).
LIMA = timezone(timedelta(hours=-5))


def _retry_after_seconds(headers):
    # RFC 9110: Retry-After es un número de segundos o una fecha HTTP. Con fecha, la espera se
    # mide contra el header Date de la misma respuesta, no contra el reloj local.
    value = headers.get("Retry-After", "1").strip()
    if value.isdigit():
        return int(value)
    wait = parsedate_to_datetime(value) - parsedate_to_datetime(headers["Date"])
    return max(0, int(wait.total_seconds()))


def _get_page(client, cursor, sleep):
    params = {"limit": PAGE_LIMIT}
    if cursor is not None:
        params["cursor"] = cursor
    rate_retries = 0
    server_retries = 0
    while True:
        resp = client.get("/orders", params=params)
        if resp.status_code == 200:
            return resp.json()
        if resp.status_code == 429:
            if rate_retries >= MAX_RATE_LIMIT_RETRIES:
                raise RateLimitExceeded(f"429 persistente con cursor={cursor}")
            sleep(_retry_after_seconds(resp.headers))
            rate_retries += 1
        elif 500 <= resp.status_code < 600:
            if server_retries >= len(SERVER_BACKOFF):
                raise UpstreamError(f"HTTP {resp.status_code} persistente")
            sleep(SERVER_BACKOFF[server_retries])
            server_retries += 1
        else:
            raise UpstreamError(f"HTTP {resp.status_code}")


def _parse_datetime(value):
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=LIMA)
    return parsed.astimezone(timezone.utc)


def _to_cents(total):
    # Los pedidos migrados traen el total como número JSON: str() evita arrastrar el error del float.
    return int((Decimal(str(total)) * 100).to_integral_value(rounding=ROUND_HALF_UP))


def fetch_all_orders(client, sleep=time.sleep):
    latest = {}
    cursor = None
    while True:
        body = _get_page(client, cursor, sleep)
        for raw in body["data"]:
            current = latest.get(raw["id"])
            if current is None or _parse_datetime(raw["updated_at"]) > _parse_datetime(current["updated_at"]):
                latest[raw["id"]] = raw
        cursor = body.get("next_cursor")
        if cursor is None:
            break

    orders = [
        {
            "id": raw["id"],
            "total_cents": _to_cents(raw["total"]),
            "status": raw["status"],
            "created_at": _parse_datetime(raw["created_at"]),
        }
        for raw in latest.values()
        if raw["status"] != "cancelled"
    ]
    return sorted(orders, key=lambda o: (o["created_at"], o["id"]))
